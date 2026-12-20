//! 1-UIP conflict resolution over active [`trail::BranchTrail`] histories, dual-infeasibility
//! nogood extraction, and epoch-barrier learned clause emission.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::{BigInt, Sign};
use num_traits::{ToPrimitive as _, Zero as _};

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{self, column, constraint, objective};
use milp_core::space::{node as space_node, validity};
use milp_model::kernel::{cert_policy, conflict, metrics, model, structure, trail as kernel_trail};
use milp_model::lp_bridge::session;
use milp_model::policy;

use crate::branch::{explain, pseudocost, state, store, trail, validity_guard};

mod dispatch;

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
            && let Some(analysis) = extract_farkas_conflict(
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
                let mut cols: BTreeSet<column::Id> = analysis.support_columns.into_iter().collect();
                cols.extend(sym.conflict_columns);
                sym.conflict_columns = cols.into_iter().collect();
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
                let mut cols: BTreeSet<column::Id> = analysis.support_columns.into_iter().collect();
                cols.extend(sym.conflict_columns);
                sym.conflict_columns = cols.into_iter().collect();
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
                    u64::try_from(initial_conflict.len()).unwrap_or(u64::MAX),
                );
                let norm = kernel_trail::normalize_disjunction(initial_conflict);
                if norm.is_empty() || norm.len() > ctx.max_clause_len {
                    return LearnSummary::default();
                }
                (norm, 1, branch_trail.depth(), Vec::new())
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

        // Compose validity from resolved premise clauses and symmetry taint before storing/exporting.
        let mut clause_validity = ctx.base_validity;
        let mut validity_ok = true;
        for cid in resolved_clauses {
            let Some(v) = store.clause_validity(cid) else {
                validity_ok = false;
                break;
            };
            let Some(joined) = join_validity(clause_validity, v, ctx.lineage) else {
                validity_ok = false;
                break;
            };
            clause_validity = joined;
        }
        if validity_ok && any_taint {
            if let Some(joined) = join_validity(
                clause_validity,
                validity::Validity::below(ctx.node_id),
                ctx.lineage,
            ) {
                clause_validity = joined;
            } else {
                validity_ok = false;
            }
        }

        let is_certified = cert_policy::CertificationPolicy::from_mode(ctx.certified).is_vipr();
        let mut clause_id = None;
        let mut delta_clause = None;
        if validity_ok && !is_certified && ctx.clauses_enabled.is_on() {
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
        } else {
            // No insertion charge follows: pay for the per-literal taint and column sweep here.
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(norm_lits.len()).unwrap_or(u64::MAX),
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
        if cert_policy::CertificationPolicy::from_mode(ctx.certified).is_vipr()
            || !ctx.clauses_enabled.is_on()
            || ctx.max_clause_len == 0
        {
            return LearnSummary::default();
        }
        let mut lits = Vec::new();
        let mut any_taint = false;
        let mut clause_validity = ctx.base_validity;
        let mut visited = 0_u64;
        let mut aborted = false;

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

        if any_taint {
            let Some(j) = join_validity(
                clause_validity,
                validity::Validity::below(ctx.node_id),
                ctx.lineage,
            ) else {
                return LearnSummary::default();
            };
            clause_validity = j;
        }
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

struct FarkasConflictAnalysis {
    support_columns: Vec<column::Id>,
    initial_literals: Vec<kernel_trail::Literal>,
    validity: validity::Validity,
}

enum NarrowFarkas {
    Done {
        analysis: Option<FarkasConflictAnalysis>,
        ops: u64,
    },
    Overflow {
        ops: u64,
    },
}

#[derive(Clone, Copy)]
enum ResolvedRowTerms<'a> {
    Linear(&'a [model::CsrTerm]),
    Unit(&'a [column::Id]),
    Pairs(&'a [(column::Id, i64)]),
}

fn checked_mul_pow2_i128(val: i128, shift: u32) -> Option<i128> {
    if val == 0 || shift == 0 {
        return Some(val);
    }
    if shift >= 127 {
        return None;
    }
    let shifted = val.wrapping_shl(shift);
    ((shifted >> shift) == val).then_some(shifted)
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn resolve_farkas_row<'a>(
    ctx: LearnContext<'a>,
    active_level: objective::LevelId,
    origin: &'a session::FarkasRowOrigin,
    validity_scope: validity::Validity,
) -> Option<(validity::Validity, domain::Range, ResolvedRowTerms<'a>, u64)> {
    let km = ctx.kernel_model;
    match origin {
        session::FarkasRowOrigin::LinearRow(slot) => {
            let row_spec = km.linear_rows().get(*slot)?;
            let row_val = row_origin_validity(row_spec.origin, ctx.base_validity, active_level);
            let joined = join_validity(validity_scope, row_val, ctx.lineage)?;
            let terms = km.linear_terms(*slot);
            let op = u64::try_from(terms.len()).unwrap_or(1).max(1);
            Some((joined, row_spec.range, ResolvedRowTerms::Linear(terms), op))
        }
        session::FarkasRowOrigin::CardinalityRow(slot) => {
            let card_spec = km.cardinalities().get(*slot)?;
            let joined = join_validity(
                validity_scope,
                row_origin_validity(card_spec.origin, ctx.base_validity, active_level),
                ctx.lineage,
            )?;
            let cols = km.cardinality_columns(*slot);
            let op = u64::try_from(cols.len()).unwrap_or(1).max(1);
            Some((
                joined,
                card_spec.sense.to_domain_range(card_spec.rhs),
                ResolvedRowTerms::Unit(cols),
                op,
            ))
        }
        session::FarkasRowOrigin::GlobalCut { terms, range } => {
            let cut_val = objective::View::new(active_level, objective::Position::Last).at_cutoff();
            let joined = join_validity(validity_scope, cut_val, ctx.lineage)?;
            let op = u64::try_from(terms.len()).unwrap_or(1).max(1);
            Some((joined, *range, ResolvedRowTerms::Pairs(terms), op))
        }
        session::FarkasRowOrigin::NodeLocal { terms, range } => {
            let joined = join_validity(
                validity_scope,
                validity::Validity::below(ctx.node_id),
                ctx.lineage,
            )?;
            let op = u64::try_from(terms.len()).unwrap_or(1).max(1);
            Some((joined, *range, ResolvedRowTerms::Pairs(terms), op))
        }
    }
}

trait ExactWeight: Ord + Clone {
    fn is_zero_weight(&self) -> bool;
    fn checked_mul_u64(&self, rhs: u64) -> Option<Self>;
    fn checked_sub_assign(&mut self, rhs: &Self) -> bool;
    fn floor_div_u64(num: &Self, den: &Self) -> u64;
}

impl ExactWeight for u128 {
    fn is_zero_weight(&self) -> bool {
        *self == 0
    }

    fn checked_mul_u64(&self, rhs: u64) -> Option<Self> {
        self.checked_mul(u128::from(rhs))
    }

    fn checked_sub_assign(&mut self, rhs: &Self) -> bool {
        if let Some(next) = self.checked_sub(*rhs) {
            *self = next;
            true
        } else {
            false
        }
    }

    fn floor_div_u64(num: &Self, den: &Self) -> u64 {
        num.checked_div(*den)
            .map_or(0, |q| u64::try_from(q).unwrap_or(u64::MAX))
    }
}

impl ExactWeight for BigInt {
    fn is_zero_weight(&self) -> bool {
        <BigInt as num_traits::Zero>::is_zero(self)
    }

    fn checked_mul_u64(&self, rhs: u64) -> Option<Self> {
        Some(self * BigInt::from(rhs))
    }

    fn checked_sub_assign(&mut self, rhs: &Self) -> bool {
        if *self >= *rhs {
            *self -= rhs;
            true
        } else {
            false
        }
    }

    fn floor_div_u64(num: &Self, den: &Self) -> u64 {
        num.checked_div(den)
            .map_or(0, |q| q.to_u64().unwrap_or(u64::MAX))
    }
}

struct DualProofCandidate<W> {
    col: column::Id,
    side_used: domain::Side,
    bound_val: i64,
    root_bound: Option<i64>,
    abs_coeff: W,
    origin: trail::BoxOrigin,
}

#[derive(Clone, Copy)]
struct FarkasColumnBound {
    side_used: domain::Side,
    bound_val: i64,
    root_bound: Option<i64>,
    at_root: bool,
    origin: trail::BoxOrigin,
}

#[derive(Clone, Copy)]
struct WidenEnv<'a> {
    ctx: LearnContext<'a>,
    active_position: objective::Position,
    branch_trail: &'a trail::BranchTrail,
    clauses: &'a conflict::ConflictStore,
}

fn max_literal_shift(side_used: domain::Side, bound_val: i64) -> u64 {
    let dist = match side_used {
        domain::Side::Lower => i128::from(bound_val) - (i128::from(-domain::BOUND_LIMIT) + 1),
        domain::Side::Upper => (i128::from(domain::BOUND_LIMIT) - 1) - i128::from(bound_val),
    };
    u64::try_from(dist.max(0)).unwrap_or(0)
}

fn apply_widening_step(side_used: domain::Side, bound_val: i64, step: u64) -> Option<i64> {
    let moved = match side_used {
        domain::Side::Lower => i128::from(bound_val) - i128::from(step),
        domain::Side::Upper => i128::from(bound_val) + i128::from(step),
    };
    i64::try_from(moved).ok()
}

fn negated_integer_literal(
    col: column::Id,
    side_used: domain::Side,
    widened_bound: i64,
) -> Option<kernel_trail::Literal> {
    match side_used {
        domain::Side::Lower => widened_bound
            .checked_sub(1)
            .map(|v| kernel_trail::Literal::upper(col, v)),
        domain::Side::Upper => widened_bound
            .checked_add(1)
            .map(|v| kernel_trail::Literal::lower(col, v)),
    }
}

fn narrow_validity_from_trail(
    env: WidenEnv<'_>,
    col: column::Id,
    side_used: domain::Side,
    threshold: i64,
    validity_scope: &mut validity::Validity,
) -> Option<()> {
    validity_guard::narrow_farkas_premise(
        env.ctx.kernel_model,
        env.ctx.structure,
        env.branch_trail,
        env.clauses,
        (
            env.ctx.base_validity,
            env.ctx.active_level,
            env.active_position,
            env.ctx.lineage,
            env.ctx.node_id,
        ),
        (col, side_used, threshold),
        validity_scope,
    )
}

// Relaxes steered non-exact bounds when slack permits and widens surviving general-integer
// bounds strictly toward their root limits using remaining integer infeasibility slack.
fn widen_farkas_candidates<W: ExactWeight>(
    env: WidenEnv<'_>,
    candidates: Vec<DualProofCandidate<W>>,
    mut slack: W,
    mut validity_scope: validity::Validity,
    ops: &mut u64,
) -> Option<(Vec<kernel_trail::Literal>, validity::Validity)> {
    if slack.is_zero_weight() {
        let mut lits = Vec::with_capacity(candidates.len());
        // The caller's `acc` scan already charged 1 op per candidate; avoid
        // double-charging `Correction384` work units on zero-slack rays.
        for c in candidates {
            if c.origin != trail::BoxOrigin::Exact {
                return None;
            }
            narrow_validity_from_trail(env, c.col, c.side_used, c.bound_val, &mut validity_scope)?;
            lits.push(negated_integer_literal(c.col, c.side_used, c.bound_val)?);
        }
        return Some((lits, validity_scope));
    }

    let mut exact = Vec::with_capacity(candidates.len());
    for c in candidates {
        *ops = ops.saturating_add(1);
        if c.origin == trail::BoxOrigin::Exact {
            exact.push(c);
            continue;
        }
        let root = c.root_bound?;
        let delta = c.bound_val.abs_diff(root);
        let cost = c.abs_coeff.checked_mul_u64(delta)?;
        if !slack.checked_sub_assign(&cost) {
            return None;
        }
    }

    let mut lits = Vec::with_capacity(exact.len());
    for c in exact {
        *ops = ops.saturating_add(1);
        let mut widened = c.bound_val;
        if slack >= c.abs_coeff {
            let raw_step = W::floor_div_u64(&slack, &c.abs_coeff);
            let max_strict = match c.root_bound {
                Some(root) => c.bound_val.abs_diff(root).saturating_sub(1),
                None => u64::MAX,
            };
            let max_repr = max_literal_shift(c.side_used, c.bound_val);
            let step = raw_step.min(max_strict).min(max_repr);
            if step > 0
                && let Some(cost) = c.abs_coeff.checked_mul_u64(step)
                && let Some(next_bound) = apply_widening_step(c.side_used, c.bound_val, step)
                && slack.checked_sub_assign(&cost)
            {
                widened = next_bound;
            }
        }
        narrow_validity_from_trail(env, c.col, c.side_used, widened, &mut validity_scope)?;
        lits.push(negated_integer_literal(c.col, c.side_used, widened)?);
    }

    Some((lits, validity_scope))
}

fn read_farkas_candidate_bound(
    ctx: LearnContext<'_>,
    col: column::Id,
    is_positive_coeff: bool,
    branch_trail: &trail::BranchTrail,
) -> Option<FarkasColumnBound> {
    let col_spec = ctx.kernel_model.columns().get(col.slot())?;
    let cbox = branch_trail.box_of(col)?;
    let side_used = if is_positive_coeff {
        domain::Side::Lower
    } else {
        domain::Side::Upper
    };
    let bound_val = match side_used {
        domain::Side::Lower => cbox.lower.finite()?,
        domain::Side::Upper => cbox.upper.finite()?,
    };
    let root_bound = match side_used {
        domain::Side::Lower => col_spec.lower.finite(),
        domain::Side::Upper => col_spec.upper.finite(),
    };
    let at_root = match side_used {
        domain::Side::Lower => root_bound.is_some_and(|root_lo| bound_val <= root_lo),
        domain::Side::Upper => root_bound.is_some_and(|root_hi| bound_val >= root_hi),
    };
    let origin = branch_trail.origin_of(col, side_used);
    Some(FarkasColumnBound {
        side_used,
        bound_val,
        root_bound,
        at_root,
        origin,
    })
}

fn finalize_farkas_analysis(
    clause_ok: bool,
    strictly_infeasible: bool,
    max_clause_len: usize,
    lits: &[kernel_trail::Literal],
    support_columns: Vec<column::Id>,
    validity: validity::Validity,
) -> FarkasConflictAnalysis {
    let initial_literals = if clause_ok && strictly_infeasible && !lits.is_empty() {
        let norm = kernel_trail::normalize_disjunction(lits);
        if !norm.is_empty() && norm.len() <= max_clause_len {
            norm
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    FarkasConflictAnalysis {
        support_columns,
        initial_literals,
        validity,
    }
}

fn extract_farkas_conflict(
    ctx: LearnContext<'_>,
    active_position: objective::Position,
    ray: &session::FarkasRay,
    branch_trail: &trail::BranchTrail,
    clauses: &conflict::ConflictStore,
    clock: &mut clock::DetClock,
) -> Option<FarkasConflictAnalysis> {
    let max_exp = ray
        .entries
        .iter()
        .filter(|e| e.multiplier.numerator != 0)
        .map(|e| i32::from(e.multiplier.exponent))
        .max()?;

    match extract_farkas_narrow(ctx, active_position, max_exp, ray, branch_trail, clauses) {
        NarrowFarkas::Done { analysis, ops } => {
            clock.record(clock::CounterFamily::Correction384, ops.max(1));
            analysis
        }
        NarrowFarkas::Overflow { ops } => {
            if ops > 0 {
                clock.record(clock::CounterFamily::Correction384, ops);
            }
            extract_farkas_wide(
                ctx,
                active_position,
                max_exp,
                ray,
                branch_trail,
                clauses,
                clock,
            )
        }
    }
}

fn extract_farkas_narrow(
    ctx: LearnContext<'_>,
    active_position: objective::Position,
    max_exp: i32,
    ray: &session::FarkasRay,
    branch_trail: &trail::BranchTrail,
    clauses: &conflict::ConflictStore,
) -> NarrowFarkas {
    let km = ctx.kernel_model;
    let mut ops = 0_u64;
    let mut validity_scope = ctx.base_validity;
    let mut terms_buf: Vec<(column::Id, i128)> = Vec::new();
    let mut rhs = 0_i128;

    for entry in &ray.entries {
        ops = ops.saturating_add(1);
        if entry.multiplier.numerator == 0 {
            continue;
        }
        let Ok(shift) = u32::try_from(max_exp - i32::from(entry.multiplier.exponent)) else {
            return NarrowFarkas::Overflow { ops };
        };
        let Some(int_mult) = checked_mul_pow2_i128(i128::from(entry.multiplier.numerator), shift)
        else {
            return NarrowFarkas::Overflow { ops };
        };
        let Some(neg_mult) = int_mult.checked_neg() else {
            return NarrowFarkas::Overflow { ops };
        };

        let Some((joined, range, terms, row_ops)) =
            resolve_farkas_row(ctx, ctx.active_level, &entry.origin, validity_scope)
        else {
            return NarrowFarkas::Done {
                analysis: None,
                ops,
            };
        };
        validity_scope = joined;
        ops = ops.saturating_add(row_ops);

        let (lo, hi) = range.bounds();
        let side_rhs = if neg_mult < 0 { lo } else { hi };
        let Some(row_rhs) = side_rhs else {
            return NarrowFarkas::Done {
                analysis: None,
                ops,
            };
        };
        let Some(rhs_term) = neg_mult.checked_mul(i128::from(row_rhs)) else {
            return NarrowFarkas::Overflow { ops };
        };
        let Some(next_rhs) = rhs.checked_add(rhs_term) else {
            return NarrowFarkas::Overflow { ops };
        };
        rhs = next_rhs;

        let mut push_term = |col: column::Id, coeff: i64| -> bool {
            if coeff == 0 {
                return true;
            }
            let Some(prod) = neg_mult.checked_mul(i128::from(coeff)) else {
                return false;
            };
            terms_buf.push((col, prod));
            true
        };
        let terms_ok = match terms {
            ResolvedRowTerms::Linear(slice) => slice.iter().all(|t| push_term(t.column, t.coeff)),
            ResolvedRowTerms::Unit(cols) => cols.iter().all(|&c| push_term(c, 1_i64)),
            ResolvedRowTerms::Pairs(pairs) => pairs.iter().all(|&(c, w)| push_term(c, w)),
        };
        if !terms_ok {
            return NarrowFarkas::Overflow { ops };
        }
    }

    if terms_buf.is_empty() {
        return NarrowFarkas::Done {
            analysis: None,
            ops,
        };
    }

    terms_buf.sort_unstable_by_key(|&(col, _)| col);
    let mut acc: Vec<(column::Id, i128)> = Vec::new();
    let mut cur_col = None;
    let mut cur_val = 0_i128;

    enum FlushCol {
        Ok,
        Overflow,
        Invalid,
    }

    let mut flush_col = |col: column::Id, coeff: i128, rhs: &mut i128| -> FlushCol {
        ops = ops.saturating_add(1);
        if coeff == 0 {
            return FlushCol::Ok;
        }
        let Some(col_spec) = km.columns().get(col.slot()) else {
            return FlushCol::Invalid;
        };
        if col_spec.integrality != column::Integrality::Integer {
            let bound = if coeff > 0 {
                col_spec.lower.finite()
            } else {
                col_spec.upper.finite()
            };
            if let Some(b) = bound {
                let Some(prod) = coeff.checked_mul(i128::from(b)) else {
                    return FlushCol::Overflow;
                };
                let Some(next_rhs) = rhs.checked_sub(prod) else {
                    return FlushCol::Overflow;
                };
                *rhs = next_rhs;
                return FlushCol::Ok;
            }
        }
        acc.push((col, coeff));
        FlushCol::Ok
    };

    for &(col, val) in &terms_buf {
        if cur_col == Some(col) {
            let Some(sum) = cur_val.checked_add(val) else {
                return NarrowFarkas::Overflow { ops };
            };
            cur_val = sum;
        } else {
            if let Some(prev) = cur_col {
                match flush_col(prev, cur_val, &mut rhs) {
                    FlushCol::Ok => {}
                    FlushCol::Overflow => return NarrowFarkas::Overflow { ops },
                    FlushCol::Invalid => {
                        return NarrowFarkas::Done {
                            analysis: None,
                            ops,
                        };
                    }
                }
            }
            cur_col = Some(col);
            cur_val = val;
        }
    }
    if let Some(prev) = cur_col {
        match flush_col(prev, cur_val, &mut rhs) {
            FlushCol::Ok => {}
            FlushCol::Overflow => return NarrowFarkas::Overflow { ops },
            FlushCol::Invalid => {
                return NarrowFarkas::Done {
                    analysis: None,
                    ops,
                };
            }
        }
    }

    if acc.is_empty() {
        return NarrowFarkas::Done {
            analysis: None,
            ops,
        };
    }

    let support_columns: Vec<column::Id> = acc
        .iter()
        .map(|&(col, _)| col)
        .filter(|col| {
            km.columns()
                .get(col.slot())
                .is_some_and(|c| c.integrality == column::Integrality::Integer)
        })
        .collect();
    if support_columns.len() != acc.len() {
        return NarrowFarkas::Done {
            analysis: Some(FarkasConflictAnalysis {
                support_columns,
                initial_literals: Vec::new(),
                validity: validity_scope,
            }),
            ops,
        };
    }

    let mut g = 0_u128;
    for &(_, coeff) in &acc {
        ops = ops.saturating_add(1);
        let abs = coeff.unsigned_abs();
        g = if g == 0 { abs } else { gcd_u128(g, abs) };
    }
    if g == 0 {
        return NarrowFarkas::Done {
            analysis: None,
            ops,
        };
    }
    let Ok(g_i128) = i128::try_from(g) else {
        return NarrowFarkas::Overflow { ops };
    };
    let Some(final_rhs) = rhs.checked_div_euclid(g_i128) else {
        return NarrowFarkas::Overflow { ops };
    };

    let mut min_act = 0_i128;
    let mut candidates = Vec::new();
    for &(col, coeff) in &acc {
        ops = ops.saturating_add(1);
        let reduced = coeff / g_i128;
        let Some(bound) = read_farkas_candidate_bound(ctx, col, reduced > 0, branch_trail) else {
            return NarrowFarkas::Done {
                analysis: None,
                ops,
            };
        };
        let Some(term) = reduced.checked_mul(i128::from(bound.bound_val)) else {
            return NarrowFarkas::Overflow { ops };
        };
        let Some(next_act) = min_act.checked_add(term) else {
            return NarrowFarkas::Overflow { ops };
        };
        min_act = next_act;
        if !bound.at_root {
            candidates.push(DualProofCandidate {
                col,
                side_used: bound.side_used,
                bound_val: bound.bound_val,
                root_bound: bound.root_bound,
                abs_coeff: reduced.unsigned_abs(),
                origin: bound.origin,
            });
        }
    }

    let strictly_infeasible = min_act > final_rhs;
    let mut lits = Vec::new();
    let mut clause_ok = ctx.max_clause_len > 0 && strictly_infeasible;
    if clause_ok {
        let Some(slack_i128) = min_act
            .checked_sub(final_rhs)
            .and_then(|d| d.checked_sub(1))
        else {
            return NarrowFarkas::Overflow { ops };
        };
        let Ok(slack_u128) = u128::try_from(slack_i128) else {
            return NarrowFarkas::Overflow { ops };
        };
        if let Some((widened_lits, narrowed_val)) = widen_farkas_candidates(
            WidenEnv {
                ctx,
                active_position,
                branch_trail,
                clauses,
            },
            candidates,
            slack_u128,
            validity_scope,
            &mut ops,
        ) {
            lits = widened_lits;
            validity_scope = narrowed_val;
        } else {
            clause_ok = false;
        }
    }

    NarrowFarkas::Done {
        analysis: Some(finalize_farkas_analysis(
            clause_ok,
            strictly_infeasible,
            ctx.max_clause_len,
            &lits,
            support_columns,
            validity_scope,
        )),
        ops,
    }
}

fn extract_farkas_wide(
    ctx: LearnContext<'_>,
    active_position: objective::Position,
    max_exp: i32,
    ray: &session::FarkasRay,
    branch_trail: &trail::BranchTrail,
    clauses: &conflict::ConflictStore,
    clock: &mut clock::DetClock,
) -> Option<FarkasConflictAnalysis> {
    let km = ctx.kernel_model;
    let mut ops = 0_u64;
    let mut validity_scope = ctx.base_validity;
    let mut acc: BTreeMap<column::Id, BigInt> = BTreeMap::new();
    let mut rhs = BigInt::from(0_i64);

    for entry in &ray.entries {
        ops = ops.saturating_add(1);
        if entry.multiplier.numerator == 0 {
            continue;
        }
        let shift = usize::try_from(max_exp - i32::from(entry.multiplier.exponent)).ok()?;
        let neg_mult = -(BigInt::from(entry.multiplier.numerator) << shift);

        let Some((joined, range, terms, row_ops)) =
            resolve_farkas_row(ctx, ctx.active_level, &entry.origin, validity_scope)
        else {
            clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
            return None;
        };
        validity_scope = joined;
        ops = ops.saturating_add(row_ops);

        let ok = match terms {
            ResolvedRowTerms::Linear(slice) => accumulate_farkas_row(
                &mut acc,
                &mut rhs,
                &neg_mult,
                range,
                slice.iter().map(|t| (t.column, t.coeff)),
            ),
            ResolvedRowTerms::Unit(cols) => accumulate_farkas_row(
                &mut acc,
                &mut rhs,
                &neg_mult,
                range,
                cols.iter().map(|&c| (c, 1_i64)),
            ),
            ResolvedRowTerms::Pairs(pairs) => {
                accumulate_farkas_row(&mut acc, &mut rhs, &neg_mult, range, pairs.iter().copied())
            }
        }
        .is_some();
        if !ok {
            clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
            return None;
        }
    }

    let mut to_remove = Vec::new();
    for (col, coeff) in &acc {
        ops = ops.saturating_add(1);
        if coeff.is_zero() {
            to_remove.push(*col);
            continue;
        }
        let Some(col_spec) = km.columns().get(col.slot()) else {
            clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
            return None;
        };
        if col_spec.integrality != column::Integrality::Integer {
            let bound = if coeff.sign() == Sign::Plus {
                col_spec.lower.finite()
            } else {
                col_spec.upper.finite()
            };
            if let Some(b) = bound {
                rhs -= coeff * BigInt::from(b);
                to_remove.push(*col);
            }
        }
    }
    for col in to_remove {
        acc.remove(&col);
    }
    if acc.is_empty() {
        clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
        return None;
    }

    let support_columns: Vec<column::Id> = acc
        .keys()
        .copied()
        .filter(|col| {
            km.columns()
                .get(col.slot())
                .is_some_and(|c| c.integrality == column::Integrality::Integer)
        })
        .collect();
    if support_columns.len() != acc.len() {
        clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
        return Some(FarkasConflictAnalysis {
            support_columns,
            initial_literals: Vec::new(),
            validity: validity_scope,
        });
    }

    let mut g = BigInt::from(0_i64);
    for coeff in acc.values() {
        ops = ops.saturating_add(coeff.bits().div_ceil(64).max(1));
        let abs = BigInt::from(coeff.magnitude().clone());
        g = if g.is_zero() { abs } else { gcd_bigint(g, abs) };
    }
    if g.is_zero() {
        clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
        return None;
    }
    let final_rhs = floor_div_bigint(&rhs, &g);

    let mut min_act = BigInt::from(0_i64);
    let mut candidates = Vec::new();
    for (col, coeff) in &acc {
        ops = ops.saturating_add(1);
        let reduced = coeff / &g;
        let Some(bound) =
            read_farkas_candidate_bound(ctx, *col, reduced.sign() == Sign::Plus, branch_trail)
        else {
            clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
            return None;
        };
        min_act += &reduced * BigInt::from(bound.bound_val);
        if !bound.at_root {
            candidates.push(DualProofCandidate {
                col: *col,
                side_used: bound.side_used,
                bound_val: bound.bound_val,
                root_bound: bound.root_bound,
                abs_coeff: BigInt::from(reduced.magnitude().clone()),
                origin: bound.origin,
            });
        }
    }

    let strictly_infeasible = min_act > final_rhs;
    let mut lits = Vec::new();
    let mut clause_ok = ctx.max_clause_len > 0 && strictly_infeasible;
    if clause_ok {
        let slack = &min_act - &final_rhs - BigInt::from(1_i8);
        if let Some((widened_lits, narrowed_val)) = widen_farkas_candidates(
            WidenEnv {
                ctx,
                active_position,
                branch_trail,
                clauses,
            },
            candidates,
            slack,
            validity_scope,
            &mut ops,
        ) {
            lits = widened_lits;
            validity_scope = narrowed_val;
        } else {
            clause_ok = false;
        }
    }

    clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));

    Some(finalize_farkas_analysis(
        clause_ok,
        strictly_infeasible,
        ctx.max_clause_len,
        &lits,
        support_columns,
        validity_scope,
    ))
}

fn row_origin_validity(
    origin: constraint::Origin,
    base_validity: validity::Validity,
    active_level: objective::LevelId,
) -> validity::Validity {
    validity_guard::origin_validity(origin, base_validity, active_level)
}

fn join_validity(
    lhs: validity::Validity,
    rhs: validity::Validity,
    lineage: Option<&space_node::Lineage>,
) -> Option<validity::Validity> {
    validity_guard::join_validity(lhs, rhs, lineage)
}

fn accumulate_farkas_row(
    acc: &mut BTreeMap<column::Id, BigInt>,
    rhs: &mut BigInt,
    neg_mult: &BigInt,
    range: domain::Range,
    terms: impl Iterator<Item = (column::Id, i64)>,
) -> Option<()> {
    let (lo, hi) = range.bounds();
    let row_rhs = if neg_mult.sign() == Sign::Minus {
        lo?
    } else {
        hi?
    };
    *rhs += neg_mult * BigInt::from(row_rhs);
    for (col, coeff) in terms {
        if coeff != 0 {
            let delta = neg_mult * BigInt::from(coeff);
            let entry = acc.entry(col).or_insert_with(|| BigInt::from(0_i64));
            *entry += delta;
        }
    }

    Some(())
}

fn gcd_bigint(mut a: BigInt, mut b: BigInt) -> BigInt {
    while !b.is_zero() {
        let r = a % &b;
        a = b;
        b = r;
    }

    a
}

fn floor_div_bigint(num: &BigInt, den: &BigInt) -> BigInt {
    let q = num / den;
    let r = num % den;
    if !r.is_zero() && ((num.sign() == Sign::Minus) != (den.sign() == Sign::Minus)) {
        q - BigInt::from(1_i8)
    } else {
        q
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::space::node as space_node;
    use milp_model::kernel::{conflict, model, structure, trail as kernel_trail};
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    use crate::branch::{learn, trail};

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

        // Certified Farkas ray extracts a tight learned clause excluding uninvolved variables.
        let mut x2_mb = builder::Builder::new();
        let a = x2_mb.add_binary().unwrap();
        let b = x2_mb.add_binary().unwrap();
        let c = x2_mb.add_binary().unwrap();
        x2_mb
            .add_linear_domain(
                vec![(a, 1), (b, 1)],
                domain::Range::AtLeast(2),
                milp_core::problem::constraint::Origin::Model(
                    milp_core::problem::constraint::Tag::new(0),
                ),
            )
            .unwrap();
        x2_mb
            .add_level(
                objective::Sense::Minimize,
                vec![(a, 1), (b, 1), (c, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let f_prob = x2_mb.build().unwrap();
        let f_km = model::Model::from_problem(&f_prob).unwrap();
        let mut f_tr = trail::BranchTrail::from_model(&f_km, global);
        // Push an unrelated decision on `c` first, then `a == 0`.
        let _ = f_tr
            .push_decision(kernel_trail::Literal::lower(c, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = f_tr
            .push_decision(kernel_trail::Literal::upper(a, 0), trail::BoxOrigin::Exact)
            .unwrap();
        let mut f_lp = milp_model::lp_bridge::session::LpSession::from_problem(
            &f_prob,
            policy::LpBridgePolicy::default(),
        )
        .unwrap();
        let _ = f_lp.tighten_column(c, domain::Side::Lower, 1).unwrap();
        let _ = f_lp.tighten_column(a, domain::Side::Upper, 0).unwrap();
        let lp_out = f_lp
            .solve(
                milp_model::lp_bridge::session::LpRequest::from_policy(
                    &policy::LpBridgePolicy::default(),
                ),
                None,
                &mut clk,
            )
            .unwrap();
        assert!(matches!(
            lp_out,
            milp_model::lp_bridge::session::LpOutcome::Infeasible { .. }
        ));
        let f_ray = f_lp.last_farkas_ray().expect("farkas ray").clone();
        let f_bundle =
            crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(f_prob)).unwrap();
        let f_ctx = crate::branch::state::LevelContext::new(f_bundle, 0, None);
        let f_node = crate::branch::store::StoredNode::root(node_id, 0);
        let mut f_store = conflict::ConflictStore::with_limits(64, 16);
        let mut f_metrics = milp_model::kernel::metrics::MetricsDelta::default();
        let mut f_pc = crate::branch::pseudocost::PendingPseudocostUpdates::new();
        let mut f_exported = Vec::new();
        learn::ConflictAnalyzer::record_farkas_infeasible(
            (&f_ctx, &f_node, policy::MipPolicy::default()),
            Some(&f_ray),
            &f_tr,
            &mut f_store,
            learn::ConflictRecordingTargets {
                metrics: &mut f_metrics,
                pseudocosts: &mut f_pc,
                learned_clauses: &mut f_exported,
            },
            &mut clk,
        );
        // Tight Farkas conflict yields unit `(a >= 1)` without mentioning unrelated `c`.
        assert_eq!(f_exported.len(), 1);
        assert_eq!(
            f_exported.first().unwrap().literals,
            vec![kernel_trail::Literal::lower(a, 1)]
        );
        assert!(f_pc.conflict_bumps.iter().any(|&(col, _)| col == a));

        let _ = column::Integrality::Integer;
    }

    #[test]
    fn extract_farkas_narrow_matches_wide_across_exponent_and_overflow_ladder() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let c0 = mb
            .add_column(column::Column::bounded(2, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        // Cut 0: x0 + x1 + c0 >= 3 -> (when c0 >= 2, active; on backtrack we test x0 <= 0, x1 <= 0)
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 1), (c0, 1)],
            domain::Range::AtLeast(4),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 3), (c0, -1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let node_id = space_node::NodeId::new(0, 1);
        let global = structure::global_validity();
        let mut tr = trail::BranchTrail::from_model(&km, global);
        let _ = tr
            .push_decision(kernel_trail::Literal::upper(x0, 0), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .push_decision(kernel_trail::Literal::upper(x1, 0), trail::BoxOrigin::Exact)
            .unwrap();
        let bundle =
            crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(prob)).unwrap();
        let ctx = crate::branch::state::LevelContext::new(bundle, 0, None);
        let node = crate::branch::store::StoredNode::root(node_id, 0);
        let l_ctx = learn::build_learn_context(&ctx, &node, policy::MipPolicy::default());
        let store = conflict::ConflictStore::with_limits(64, 16);

        // Positive, negative, and continuous-cancellation cases: narrow matches wide bit-identically.
        for (n0, e0, n1, e1) in [(3_i64, -2_i16, 2_i64, 1_i16), (1, 0, 1, 0), (3, 5, 2, 2)] {
            let ray = session::FarkasRay {
                entries: vec![
                    session::FarkasRayEntry {
                        origin: session::FarkasRowOrigin::LinearRow(0),
                        multiplier: session::DyadicMultiplier {
                            numerator: n0,
                            exponent: e0,
                        },
                    },
                    session::FarkasRayEntry {
                        origin: session::FarkasRowOrigin::LinearRow(1),
                        multiplier: session::DyadicMultiplier {
                            numerator: n1,
                            exponent: e1,
                        },
                    },
                ],
            };
            let max_exp = i32::from(e0.max(e1));
            let mut wide_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut narrow_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let wide = learn::extract_farkas_wide(
                l_ctx,
                objective::Position::Last,
                max_exp,
                &ray,
                &tr,
                &store,
                &mut wide_clk,
            )
            .unwrap();
            let narrow = learn::extract_farkas_conflict(
                l_ctx,
                objective::Position::Last,
                &ray,
                &tr,
                &store,
                &mut narrow_clk,
            )
            .unwrap();
            assert_eq!(narrow.support_columns, wide.support_columns, "({e0},{e1})");
            assert_eq!(
                narrow.initial_literals, wide.initial_literals,
                "({e0},{e1})"
            );
            assert_eq!(narrow.validity, wide.validity, "({e0},{e1})");
            assert!(narrow_clk.family_count(clock::CounterFamily::Correction384) > 0);
            assert_eq!(
                narrow_clk.family_count(clock::CounterFamily::CorrectionWide),
                0
            );
        }

        // Large exponent spread (> 126) forces NarrowFarkas::Overflow -> wide fallback.
        let overflow_ray = session::FarkasRay {
            entries: vec![
                session::FarkasRayEntry {
                    origin: session::FarkasRowOrigin::LinearRow(0),
                    multiplier: session::DyadicMultiplier {
                        numerator: 1,
                        exponent: 100,
                    },
                },
                session::FarkasRayEntry {
                    origin: session::FarkasRowOrigin::LinearRow(1),
                    multiplier: session::DyadicMultiplier {
                        numerator: 1,
                        exponent: -40,
                    },
                },
            ],
        };
        let mut overflow_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let res = learn::extract_farkas_conflict(
            l_ctx,
            objective::Position::Last,
            &overflow_ray,
            &tr,
            &store,
            &mut overflow_clk,
        )
        .unwrap();
        assert!(!res.initial_literals.is_empty());
        assert!(overflow_clk.family_count(clock::CounterFamily::CorrectionWide) > 0);
    }

    #[test]
    fn farkas_bound_widening_widens_general_integers_and_relaxes_steered_bounds() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 10).unwrap();
        let x1 = mb.add_integer(0, 10).unwrap();
        let x2 = mb.add_binary().unwrap();
        // 2*x0 + 3*x1 + 1*x2 <= 10
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 3), (x2, 1)],
            domain::Range::AtMost(10),
            constraint::Origin::Model(constraint::Tag::new(0)),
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
        let node_id = space_node::NodeId::new(0, 1);
        let global = structure::global_validity();
        let ray = session::FarkasRay {
            entries: vec![session::FarkasRayEntry {
                origin: session::FarkasRowOrigin::LinearRow(0),
                multiplier: session::DyadicMultiplier {
                    numerator: -1,
                    exponent: 0,
                },
            }],
        };
        let bundle =
            crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(prob)).unwrap();
        let ctx = crate::branch::state::LevelContext::new(bundle, 0, None);
        let node = crate::branch::store::StoredNode::root(node_id, 0);
        let l_ctx = learn::build_learn_context(&ctx, &node, policy::MipPolicy::default());
        let store = conflict::ConflictStore::with_limits(64, 16);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        // Case A: Steered x2 == 1 has cost 1 <= slack 9 -> relaxed (slack = 8), then x0 >= 5 widens
        // by 8/2 = 4 down to x0 >= 1 (lit x0 <= 0) while x1 >= 3 keeps x1 <= 2.
        let mut tr_steered = trail::BranchTrail::from_model(&km, global);
        let _ = tr_steered
            .push_decision(kernel_trail::Literal::lower(x0, 5), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr_steered
            .push_decision(kernel_trail::Literal::lower(x1, 3), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr_steered
            .push_decision(
                kernel_trail::Literal::lower(x2, 1),
                trail::BoxOrigin::Steered,
            )
            .unwrap();
        let analysis_a = learn::extract_farkas_conflict(
            l_ctx,
            objective::Position::Last,
            &ray,
            &tr_steered,
            &store,
            &mut clk,
        )
        .unwrap();
        assert_eq!(
            analysis_a.initial_literals,
            vec![
                kernel_trail::Literal::upper(x0, 0),
                kernel_trail::Literal::upper(x1, 2),
            ]
        );

        // Case B: Insufficient slack to relax steered x1 >= 3 (cost 9 > slack 0) suppresses clause.
        let mut tr_tight = trail::BranchTrail::from_model(&km, global);
        let _ = tr_tight
            .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr_tight
            .push_decision(
                kernel_trail::Literal::lower(x1, 3),
                trail::BoxOrigin::Steered,
            )
            .unwrap();
        let analysis_b = learn::extract_farkas_conflict(
            l_ctx,
            objective::Position::Last,
            &ray,
            &tr_tight,
            &store,
            &mut clk,
        )
        .unwrap();
        assert!(analysis_b.initial_literals.is_empty());

        // Case C: Zero-slack exact integers fast-path emits un-widened negated literals.
        let mut tr_zero = trail::BranchTrail::from_model(&km, global);
        let _ = tr_zero
            .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr_zero
            .push_decision(kernel_trail::Literal::lower(x1, 3), trail::BoxOrigin::Exact)
            .unwrap();
        let analysis_c = learn::extract_farkas_conflict(
            l_ctx,
            objective::Position::Last,
            &ray,
            &tr_zero,
            &store,
            &mut clk,
        )
        .unwrap();
        assert_eq!(
            analysis_c.initial_literals,
            vec![
                kernel_trail::Literal::upper(x0, 0),
                kernel_trail::Literal::upper(x1, 2),
            ]
        );
    }

    #[test]
    fn farkas_bound_widening_continuity_ladder() {
        for width_w in [5_i64, 8, 12, 16] {
            for slack_steps in [0_i64, 1, 2, 4] {
                let mut mb = builder::Builder::new();
                let x_main = mb.add_integer(0, 32).unwrap();
                let cap_rhs = 2 * (width_w - slack_steps) - 1;
                mb.add_linear_domain(
                    vec![(x_main, 2)],
                    domain::Range::AtMost(cap_rhs),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .unwrap();
                mb.add_level(
                    objective::Sense::Minimize,
                    vec![(x_main, 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
                let prob = mb.build().unwrap();
                let km = model::Model::from_problem(&prob).unwrap();
                let mut tr = trail::BranchTrail::from_model(&km, structure::global_validity());
                let _ = tr
                    .push_decision(
                        kernel_trail::Literal::lower(x_main, width_w),
                        trail::BoxOrigin::Exact,
                    )
                    .unwrap();
                let ray = session::FarkasRay {
                    entries: vec![session::FarkasRayEntry {
                        origin: session::FarkasRowOrigin::LinearRow(0),
                        multiplier: session::DyadicMultiplier {
                            numerator: -1,
                            exponent: 0,
                        },
                    }],
                };
                let bundle =
                    crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(prob))
                        .unwrap();
                let ctx = crate::branch::state::LevelContext::new(bundle, 0, None);
                let node = crate::branch::store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
                let l_ctx = learn::build_learn_context(&ctx, &node, policy::MipPolicy::default());
                let store = conflict::ConflictStore::with_limits(64, 16);
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
                let analysis = learn::extract_farkas_conflict(
                    l_ctx,
                    objective::Position::Last,
                    &ray,
                    &tr,
                    &store,
                    &mut clk,
                )
                .unwrap();
                let expected_lower = (width_w - slack_steps).max(1);
                assert_eq!(
                    analysis.initial_literals,
                    vec![kernel_trail::Literal::upper(x_main, expected_lower - 1)],
                    "w={width_w} steps={slack_steps}"
                );
            }
        }
    }

    #[test]
    fn farkas_widening_narrow_and_wide_agree_on_both_sides_and_steered_relaxation() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 10).unwrap();
        let x1 = mb.add_integer(0, 10).unwrap();
        let x2 = mb.add_integer(0, 10).unwrap();
        let big = mb.add_binary().unwrap();
        // Row 0: 2*x0 - 2*x1 - x2 <= -11; with x0 >= 6, x1 <= 4, steered x2 <= 8, min_act = -4 -> slack = 6.
        mb.add_linear_domain(
            vec![(x0, 2), (x1, -2), (x2, -1)],
            domain::Range::AtMost(-11),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(big, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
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
        let mut tr = trail::BranchTrail::from_model(&km, structure::global_validity());
        let _ = tr
            .push_decision(kernel_trail::Literal::lower(x0, 6), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .push_decision(kernel_trail::Literal::upper(x1, 4), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .push_decision(
                kernel_trail::Literal::upper(x2, 8),
                trail::BoxOrigin::Steered,
            )
            .unwrap();

        let bundle =
            crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(prob)).unwrap();
        let ctx = crate::branch::state::LevelContext::new(bundle, 0, None);
        let node = crate::branch::store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
        let l_ctx = learn::build_learn_context(&ctx, &node, policy::MipPolicy::default());
        let store = conflict::ConflictStore::with_limits(64, 16);

        let narrow_ray = session::FarkasRay {
            entries: vec![session::FarkasRayEntry {
                origin: session::FarkasRowOrigin::LinearRow(0),
                multiplier: session::DyadicMultiplier {
                    numerator: -1,
                    exponent: 0,
                },
            }],
        };
        let wide_ray = session::FarkasRay {
            entries: vec![
                session::FarkasRayEntry {
                    origin: session::FarkasRowOrigin::LinearRow(0),
                    multiplier: session::DyadicMultiplier {
                        numerator: -1,
                        exponent: 0,
                    },
                },
                session::FarkasRayEntry {
                    origin: session::FarkasRowOrigin::LinearRow(1),
                    multiplier: session::DyadicMultiplier {
                        numerator: -1,
                        exponent: 130,
                    },
                },
            ],
        };
        let mut clk_n =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut clk_w =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let res_n = learn::extract_farkas_conflict(
            l_ctx,
            objective::Position::Last,
            &narrow_ray,
            &tr,
            &store,
            &mut clk_n,
        )
        .unwrap();
        let res_w = learn::extract_farkas_conflict(
            l_ctx,
            objective::Position::Last,
            &wide_ray,
            &tr,
            &store,
            &mut clk_w,
        )
        .unwrap();

        assert!(clk_w.family_count(clock::CounterFamily::CorrectionWide) > 0);
        // x2 steered upper=8 relaxes to root upper=10 (cost 2, slack 6->4); x0 lower=6 widens
        // by 2 to 4 (`x0 <= 3`), exhausting slack; x1 upper=4 stays (`x1 >= 5`).
        let expected = vec![
            kernel_trail::Literal::upper(x0, 3),
            kernel_trail::Literal::lower(x1, 5),
        ];
        assert_eq!(res_n.initial_literals, expected);
        assert_eq!(res_w.initial_literals, expected);
    }

    #[test]
    fn farkas_widening_and_1uip_preserve_node_local_and_level_reach_clause_validity() {
        use milp_core::space::validity;

        let global = structure::global_validity();
        let mip = policy::MipPolicy::default();
        let root_id = space_node::NodeId::new(0, 0);
        let node_id = space_node::NodeId::new(0, 7);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        // Case 1: Subtree-local clause implies x >= 3, then global tightening pushes x >= 5, and
        // Farkas widening widens x back to x >= 3 (`x <= 2`); learned clause must stay Below(node_id).
        let mut mb1 = builder::Builder::new();
        let y = mb1.add_binary().unwrap();
        let x = mb1.add_integer(0, 10).unwrap();
        let w = mb1.add_integer(0, 10).unwrap();
        // Global implication `-3*y + w >= 0` (so `y >= 1 => w >= 3`).
        mb1.add_linear_domain(
            vec![(y, -3), (w, 1)],
            domain::Range::AtLeast(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        // Global constraint `2*x + 2*w <= 11` (row 1).
        mb1.add_linear_domain(
            vec![(x, 2), (w, 2)],
            domain::Range::AtMost(11),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb1.add_level(
            objective::Sense::Minimize,
            vec![(y, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob1 = mb1.build().unwrap();
        let km1 = model::Model::from_problem(&prob1).unwrap();
        let bundle1 =
            crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(prob1)).unwrap();
        let ctx1 = crate::branch::state::LevelContext::new(bundle1, 0, None);
        let mut node1 = crate::branch::store::StoredNode::root(root_id, 0);
        node1.id = node_id;
        node1.tree.lineage = node1.tree.lineage.child(node_id);

        let mut store1 = conflict::ConflictStore::with_limits(64, 16);
        let c_local = store1
            .insert_with_lbd(
                &[
                    kernel_trail::Literal::upper(y, 0),
                    kernel_trail::Literal::lower(x, 3),
                ],
                validity::Validity::below(node_id),
                2,
                objective::LevelId::new(0),
                Some(&node1.tree.lineage),
                &mut clk,
            )
            .unwrap();

        let mut tr1 = trail::BranchTrail::from_model(&km1, global);
        let _ = tr1
            .push_decision(kernel_trail::Literal::lower(y, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr1
            .tighten(
                x,
                domain::Side::Lower,
                3,
                kernel_trail::TrailReason::Clause { id: c_local },
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();
        let _ = tr1
            .tighten(
                x,
                domain::Side::Lower,
                5,
                kernel_trail::TrailReason::Constraint {
                    id: constraint::Id::new(1),
                },
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();
        let _ = tr1
            .tighten(
                w,
                domain::Side::Lower,
                3,
                kernel_trail::TrailReason::Constraint {
                    id: constraint::Id::new(0),
                },
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();

        let ray1 = session::FarkasRay {
            entries: vec![session::FarkasRayEntry {
                origin: session::FarkasRowOrigin::LinearRow(1),
                multiplier: session::DyadicMultiplier {
                    numerator: -1,
                    exponent: 0,
                },
            }],
        };
        let mut metrics1 = milp_model::kernel::metrics::MetricsDelta::default();
        let mut pc1 = crate::branch::pseudocost::PendingPseudocostUpdates::new();
        let mut exported1 = Vec::new();
        learn::ConflictAnalyzer::record_farkas_infeasible(
            (&ctx1, &node1, mip),
            Some(&ray1),
            &tr1,
            &mut store1,
            learn::ConflictRecordingTargets {
                metrics: &mut metrics1,
                pseudocosts: &mut pc1,
                learned_clauses: &mut exported1,
            },
            &mut clk,
        );
        // Must NOT leak into global `exported1`, and stored unit clause must be scoped Below(node_id).
        assert!(exported1.is_empty());
        assert!(
            store1
                .units()
                .iter()
                .any(|u| u.literal == kernel_trail::Literal::upper(y, 0)
                    && u.validity.region() == validity::Region::Below(node_id))
        );

        // Case 2: Level-scoped clause (`Reach::Level(0), Region::Global`) preserves `Reach::Level(0)`
        // across both direct Farkas widening and 1-UIP clause resolution.
        let mut mb2 = builder::Builder::new();
        let yl = mb2.add_binary().unwrap();
        let xl = mb2.add_integer(0, 10).unwrap();
        mb2.add_linear_domain(
            vec![(xl, 2)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb2.add_level(
            objective::Sense::Minimize,
            vec![(yl, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        mb2.add_level(
            objective::Sense::Minimize,
            vec![(xl, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob2 = mb2.build().unwrap();
        let km2 = model::Model::from_problem(&prob2).unwrap();
        let bundle2 =
            crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::new(prob2)).unwrap();
        let ctx2 = crate::branch::state::LevelContext::new(bundle2, 0, None);
        let node2 = crate::branch::store::StoredNode::root(root_id, 0);

        let mut store2 = conflict::ConflictStore::with_limits(64, 16);
        let level0_val =
            objective::View::new(objective::LevelId::new(0), objective::Position::Last).at_cutoff();
        let c_level = store2
            .insert_with_lbd(
                &[
                    kernel_trail::Literal::upper(yl, 0),
                    kernel_trail::Literal::lower(xl, 3),
                ],
                level0_val,
                2,
                objective::LevelId::new(0),
                None,
                &mut clk,
            )
            .unwrap();

        let mut tr2 = trail::BranchTrail::from_model(&km2, global);
        let _ = tr2
            .push_decision(kernel_trail::Literal::lower(yl, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr2
            .tighten(
                xl,
                domain::Side::Lower,
                3,
                kernel_trail::TrailReason::Clause { id: c_level },
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();
        let _ = tr2
            .tighten(
                xl,
                domain::Side::Lower,
                5,
                kernel_trail::TrailReason::Constraint {
                    id: constraint::Id::new(0),
                },
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();

        let ray2 = session::FarkasRay {
            entries: vec![session::FarkasRayEntry {
                origin: session::FarkasRowOrigin::LinearRow(0),
                multiplier: session::DyadicMultiplier {
                    numerator: -1,
                    exponent: 0,
                },
            }],
        };
        let mut exported2 = Vec::new();
        learn::ConflictAnalyzer::record_farkas_infeasible(
            (&ctx2, &node2, mip),
            Some(&ray2),
            &tr2,
            &mut store2,
            learn::ConflictRecordingTargets {
                metrics: &mut metrics1,
                pseudocosts: &mut pc1,
                learned_clauses: &mut exported2,
            },
            &mut clk,
        );
        assert_eq!(exported2.len(), 1);
        assert_eq!(
            exported2.first().unwrap().validity.reach(),
            validity::Reach::Level(objective::LevelId::new(0))
        );
    }

    #[test]
    fn learn_from_infeasible_trail_aborts_on_objective_cutoff() {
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
        let global = prob.validity();
        let mut tr = trail::BranchTrail::from_model(&km, global);
        let _ = tr
            .push_decision(kernel_trail::Literal::lower(x0, 1), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .tighten(
                x1,
                domain::Side::Upper,
                0,
                kernel_trail::TrailReason::ObjectiveCutoff {
                    level: objective::LevelId::new(0),
                },
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();

        let mut store = conflict::ConflictStore::with_limits(64, 16);
        let mut exported = Vec::new();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let sum = learn::ConflictAnalyzer::learn_from_infeasible_trail(
            learn::LearnContext {
                kernel_model: &km,
                structure: None,
                active_level: objective::LevelId::new(0),
                base_validity: global,
                lineage: None,
                node_id: space_node::NodeId::new(0, 1),
                certified: policy::CertifiedMode::Off,
                clauses_enabled: policy::Switch::On,
                max_clause_len: 16,
            },
            &prob,
            &tr,
            &mut store,
            &mut exported,
            &mut clk,
        );
        assert!(sum.delta_clause.is_none());
        assert!(sum.clause_id.is_none());
        assert!(exported.is_empty());
    }

    #[test]
    fn farkas_global_cut_narrows_all_levels_to_level_cutoff() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let global = prob.validity();
        let ctx = learn::LearnContext {
            kernel_model: &km,
            structure: None,
            active_level: objective::LevelId::new(0),
            base_validity: global,
            lineage: None,
            node_id: space_node::NodeId::new(0, 2),
            certified: policy::CertifiedMode::Off,
            clauses_enabled: policy::Switch::On,
            max_clause_len: 16,
        };
        let origin = session::FarkasRowOrigin::GlobalCut {
            terms: vec![(x0, 1)],
            range: domain::Range::AtMost(0),
        };
        let (narrowed, _, _, _) =
            super::resolve_farkas_row(ctx, objective::LevelId::new(0), &origin, global)
                .expect("global cut resolves");
        assert_eq!(
            narrowed.reach(),
            milp_core::space::validity::Reach::Level(objective::LevelId::new(0))
        );
    }
}
