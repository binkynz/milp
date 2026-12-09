//! 1-UIP conflict clause analysis and Farkas cut extraction.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - Joao P. Marques-Silva, Karem A. Sakallah (1999). GRASP: A search algorithm for
//!   propositional satisfiability. IEEE Transactions on Computers 48(5):506-521.
//! - Matthew W. Moskewicz, Conor F. Madigan, Ying Zhao, Lintao Zhang, Sharad Malik (2001).
//!   Chaff: Engineering an efficient SAT solver. In Proceedings of DAC 2001, ACM, pp. 530-535.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::model::{column, level, problem, row};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain, row_origin};
use milp_exact::integer;
use milp_lp::node::{self as lp_node, cuts as lp_cuts, view as lp_view};
use milp_lp::structure;

use crate::node::{conflict, explain, state, trail};

/// Validated conflict row extracted from an exact [`lp_node::NodeFarkas`] certificate.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnedConflictRow {
    /// Sparse `(column, coefficient)` terms for `sum(terms) <= upper`.
    pub terms: Vec<(column::Id, i64)>,
    /// Exact integer upper bound.
    pub upper: i64,
    /// Exact validity scope (`Region::Global` required).
    pub validity: validity::Validity,
}

impl LearnedConflictRow {
    /// Creates a [`LearnedConflictRow`].
    #[must_use]
    pub fn new(terms: Vec<(column::Id, i64)>, upper: i64, validity: validity::Validity) -> Self {
        Self {
            terms,
            upper,
            validity,
        }
    }
}

/// Seed conflict handed to 1-UIP resolution.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConflictSeed {
    /// Contradiction from an existing conflict clause falsified at current depth.
    Clause(trail::ClauseId),
    /// Contradiction on a problem row whose activity misses its range under current boxes.
    Row(row::Id),
    /// Direct negation of falsified integer premises `(col, side, val)` at current depth.
    Premises(Vec<trail::Literal>),
}

/// Result of 1-UIP conflict analysis.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolutionOutcome {
    /// Learned conflict clause id if inserted into [`conflict::ConflictClauseStore`].
    pub learned_clause: Option<trail::ClauseId>,
    /// Columns appearing in the learned clause (used to bump branching conflict scores).
    pub learned_columns: Vec<column::Id>,
    /// Derived LBD of the learned clause.
    pub lbd: u16,
    /// Deterministic resolution steps taken.
    pub steps: usize,
}

impl ResolutionOutcome {
    /// Creates a [`ResolutionOutcome`].
    #[must_use]
    pub fn new(
        learned_clause: Option<trail::ClauseId>,
        learned_columns: Vec<column::Id>,
        lbd: u16,
        steps: usize,
    ) -> Self {
        Self {
            learned_clause,
            learned_columns,
            lbd,
            steps,
        }
    }
}

/// Probed bound tightening applied to a relaxation LP at `depth` during strong branching.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProbeLiteral {
    /// Probed column identifier.
    pub column: column::Id,
    /// Tightened bound side.
    pub side: domain::Side,
    /// Exact tightened bound value.
    pub value: i64,
    /// Decision depth of the probe (`parent_depth + 1`).
    pub depth: u32,
}

impl ProbeLiteral {
    /// Creates a [`ProbeLiteral`].
    #[must_use]
    pub const fn new(column: column::Id, side: domain::Side, value: i64, depth: u32) -> Self {
        Self {
            column,
            side,
            value,
            depth,
        }
    }
}

/// Model and structural context passed to [`ConflictAnalyzer::resolve_1uip_in`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct ResolutionContext<'a> {
    /// Working problem model.
    pub problem: &'a problem::MipProblem,
    /// Active worker domain trail.
    pub trail: &'a trail::DomainTrail,
    /// Optional level-filtered structural store enabling GUB explanations.
    pub structure: Option<&'a structure::Structure>,
}

impl<'a> ResolutionContext<'a> {
    /// Creates a [`ResolutionContext`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        trail: &'a trail::DomainTrail,
        structure: Option<&'a structure::Structure>,
    ) -> Self {
        Self {
            problem,
            trail,
            structure,
        }
    }
}

/// Stateless exact conflict analysis helpers (Farkas extraction, 1-UIP resolution, and
/// objective-cutoff propagation).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConflictAnalyzer;

impl ConflictAnalyzer {
    /// Creates a [`ConflictAnalyzer`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Extracts a globally valid integer conflict row from an exact [`lp_node::NodeFarkas`]
    /// certificate, returning `None` if validity is local or scaling exceeds `i64`.
    #[must_use]
    pub fn analyze_farkas(
        farkas: &lp_node::NodeFarkas,
        problem: &problem::MipProblem,
        level: level::Id,
        lineage: &space_node::Lineage,
        max_support: usize,
    ) -> Option<(LearnedConflictRow, Vec<column::Id>)> {
        Self::analyze_farkas_with_cuts(farkas, problem, level, lineage, max_support, &[])
    }

    /// Extracts a globally valid integer conflict row from an exact [`lp_node::NodeFarkas`]
    /// certificate over problem rows and active global cuts, returning `None` if validity is
    /// local, a cut multiplier sign is invalid, or scaling exceeds `i64`.
    #[must_use]
    pub fn analyze_farkas_with_cuts(
        farkas: &lp_node::NodeFarkas,
        problem: &problem::MipProblem,
        active_level: level::Id,
        lineage: &space_node::Lineage,
        max_support: usize,
        active_cuts: &[lp_cuts::ActiveCut],
    ) -> Option<(LearnedConflictRow, Vec<column::Id>)> {
        let mut validity_scope = farkas.proof.validity();
        if validity_scope.region() != validity::Region::Global
            || !structure::is_valid_at(validity_scope, active_level, Some(lineage))
        {
            return None;
        }

        let cut_map: BTreeMap<row_origin::RowRef, &lp_cuts::ActiveCut> = if active_cuts.is_empty() {
            BTreeMap::new()
        } else {
            active_cuts.iter().map(|ac| (ac.row_ref, ac)).collect()
        };

        // Scale rational Farkas multipliers to exact BigInt integers and sum problem/cut rows.
        let mut common_den = BigInt::from(1_i64);
        for (origin, mult) in &farkas.multipliers {
            if mult.is_zero() {
                continue;
            }
            match origin {
                lp_cuts::NodeRowOrigin::Problem(_) => {}
                lp_cuts::NodeRowOrigin::Cut(row_ref) => {
                    if !cut_map.contains_key(row_ref) {
                        return None;
                    }
                }
                lp_cuts::NodeRowOrigin::Unmapped | _ => return None,
            }
            let r = mult.to_big_rational();
            let d = r.denom();
            if !(&common_den % d).is_zero() {
                common_den = integer::lcm_bigint(&common_den, d);
            }
        }

        let mut acc: BTreeMap<column::Id, BigInt> = BTreeMap::new();
        let mut rhs = BigInt::from(0_i64);
        for (origin, mult) in &farkas.multipliers {
            let r = mult.to_big_rational();
            let int_mult = (&common_den / r.denom()) * r.numer();
            if int_mult.is_zero() {
                continue;
            }
            let neg_mult = -int_mult;

            match origin {
                lp_cuts::NodeRowOrigin::Problem(row_id) => {
                    let row_def = problem.rows().get(*row_id)?;
                    let row_validity = match row_def.origin() {
                        row::Origin::Model(_) => problem.validity(),
                        row::Origin::Level(lvl) => {
                            let view = level::View::new(lvl, level::Position::Earlier);
                            if active_level > lvl {
                                view.after()
                            } else {
                                level::View::new(active_level, level::Position::Last).at_cutoff()
                            }
                        }
                    };
                    validity_scope = validity_scope.join(row_validity)?;
                    let (lo, hi) = row_def.bounds();
                    let row_rhs = if neg_mult.is_negative() { lo? } else { hi? };
                    rhs += &neg_mult * BigInt::from(row_rhs);
                    for &(col, coeff) in row_def.terms() {
                        let delta = &neg_mult * BigInt::from(coeff);
                        let entry = acc.entry(col).or_insert_with(|| BigInt::from(0_i64));
                        *entry += delta;
                    }
                }
                lp_cuts::NodeRowOrigin::Cut(row_ref) => {
                    // Cut rows represent `sum(terms) <= upper` only, so `neg_mult` must be > 0.
                    if neg_mult.is_negative() {
                        return None;
                    }
                    let ac = cut_map.get(row_ref)?;
                    if ac.validity.region() != validity::Region::Global
                        || !structure::is_valid_at(ac.validity, active_level, Some(lineage))
                    {
                        return None;
                    }
                    validity_scope = validity_scope.join(ac.validity)?;
                    rhs += &neg_mult * BigInt::from(ac.upper);
                    for &(col, coeff) in &ac.terms {
                        let delta = &neg_mult * BigInt::from(coeff);
                        let entry = acc.entry(col).or_insert_with(|| BigInt::from(0_i64));
                        *entry += delta;
                    }
                }
                lp_cuts::NodeRowOrigin::Unmapped | _ => return None,
            }
        }

        if validity_scope.region() != validity::Region::Global
            || !structure::is_valid_at(validity_scope, active_level, Some(lineage))
        {
            return None;
        }

        acc.retain(|col, coeff| {
            if coeff.is_zero() {
                return false;
            }
            let is_cont = problem
                .columns()
                .get(*col)
                .is_some_and(|c| c.integrality() == column::Integrality::Continuous);
            if is_cont {
                // Eliminate continuous variables using root bounds if finite; fail closed if free.
                let Some(col_def) = problem.columns().get(*col) else {
                    return true;
                };
                let bound = if coeff.is_positive() {
                    col_def.lower().finite()
                } else {
                    col_def.upper().finite()
                };
                if let Some(b) = bound {
                    rhs -= &*coeff * BigInt::from(b);
                    return false;
                }
            }
            true
        });

        if acc.is_empty() || acc.len() > max_support {
            return None;
        }

        let mut g = BigInt::from(0_i64);
        for coeff in acc.values() {
            let abs = coeff.abs();
            g = if g.is_zero() {
                abs
            } else {
                integer::gcd_bigint(&g, &abs)
            };
        }
        if g.is_zero() {
            return None;
        }

        let all_int = acc.keys().all(|c| {
            problem
                .columns()
                .get(*c)
                .is_some_and(|d| d.integrality() == column::Integrality::Integer)
        });
        let final_rhs = if all_int {
            explain::floor_div_bigint(&rhs, &g)
        } else {
            let g_all = integer::gcd_bigint(&g, &rhs.abs());
            g = g_all.clone();
            &rhs / &g_all
        };

        let upper = final_rhs.to_i64()?;
        let mut terms = Vec::with_capacity(acc.len());
        let mut cols = Vec::with_capacity(acc.len());
        for (col, coeff) in acc {
            let reduced = (&coeff / &g).to_i64()?;
            if reduced != 0 && domain::Coefficient::admits(i128::from(reduced)) {
                terms.push((col, reduced));
                cols.push(col);
            } else if reduced != 0 {
                return None;
            }
        }
        if terms.is_empty() {
            return None;
        }

        Some((
            LearnedConflictRow {
                terms,
                upper,
                validity: validity_scope,
            },
            cols,
        ))
    }

    /// Converts a globally valid [`LearnedConflictRow`] into a short normalized conflict clause
    /// against exact bounds on `trail`, returning `None` if any column is non-integral, lacks an
    /// exact contradicting bound, is tainted by symmetry, or exceeds `max_len` literals.
    #[must_use]
    pub fn farkas_row_to_clause_with_trail(
        row: &LearnedConflictRow,
        problem: &problem::MipProblem,
        trail: &trail::DomainTrail,
        max_len: usize,
    ) -> Option<state::LearnedClauseRecord> {
        let lits = farkas_row_to_clause_lits(row, problem, max_len, |col| {
            let bounds = trail.bounds(col)?;
            let origin = trail.origin(col)?;
            Some((bounds, origin))
        })?;
        let lbd = explain::compute_clause_lbd_if_untainted(&lits, problem, trail, None)?;

        Some(state::LearnedClauseRecord::new(lits, lbd, row.validity))
    }

    /// Converts a globally valid [`LearnedConflictRow`] into a short normalized conflict clause
    /// against exact active bounds in `lp`, returning `None` if any column is non-integral, lacks
    /// an exact contradicting bound, or exceeds `max_len` literals.
    ///
    /// Because [`lp_node::NodeLp`] does not track branching decision levels, this fallback sets
    /// `lbd = lits.len().max(1)`. Prefer [`Self::farkas_row_to_clause_with_lp_with_trail`] when a
    /// [`trail::DomainTrail`] is available so LBD counts distinct decision levels.
    #[must_use]
    pub fn farkas_row_to_clause_with_lp(
        row: &LearnedConflictRow,
        problem: &problem::MipProblem,
        lp: &lp_node::NodeLp,
        max_len: usize,
    ) -> Option<state::LearnedClauseRecord> {
        let lits = farkas_row_to_clause_lits_from_lp(row, problem, lp, max_len)?;
        let lbd = u16::try_from(lits.len().max(1)).unwrap_or(u16::MAX);

        Some(state::LearnedClauseRecord::new(lits, lbd, row.validity))
    }

    /// Converts a globally valid [`LearnedConflictRow`] into a short normalized conflict clause
    /// against exact active bounds in `lp`, computing true distinct-decision-level LBD from
    /// `trail` and an optional probed bound `probe`, and returning `None` if any column is
    /// non-integral, lacks an exact contradicting bound, is tainted by symmetry, or exceeds
    /// `max_len` literals.
    #[must_use]
    pub fn farkas_row_to_clause_with_lp_with_trail(
        row: &LearnedConflictRow,
        problem: &problem::MipProblem,
        lp: &lp_node::NodeLp,
        trail: &trail::DomainTrail,
        probe: Option<ProbeLiteral>,
        max_len: usize,
    ) -> Option<state::LearnedClauseRecord> {
        let lits = farkas_row_to_clause_lits_from_lp(row, problem, lp, max_len)?;
        let lbd = explain::compute_clause_lbd_if_untainted(&lits, problem, trail, probe)?;

        Some(state::LearnedClauseRecord::new(lits, lbd, row.validity))
    }

    /// Performs bounded 1-UIP resolution over `trail` at `depth > 0`, inserting the learned
    /// conflict clause into `clauses` and returning learned columns for conflict bumping.
    pub fn resolve_1uip(
        problem: &problem::MipProblem,
        trail: &trail::DomainTrail,
        seed: ConflictSeed,
        depth: u32,
        level: level::Id,
        clauses: &mut conflict::ConflictClauseStore,
        live_clauses: &BTreeSet<trail::ClauseId>,
    ) -> ResolutionOutcome {
        Self::resolve_1uip_in(
            ResolutionContext::new(problem, trail, None),
            seed,
            depth,
            level,
            clauses,
            live_clauses,
        )
    }

    /// Performs bounded 1-UIP resolution using [`ResolutionContext`] (including optional
    /// [`structure::Structure`] GUB link explanations).
    pub fn resolve_1uip_in(
        ctx: ResolutionContext<'_>,
        seed: ConflictSeed,
        depth: u32,
        level: level::Id,
        clauses: &mut conflict::ConflictClauseStore,
        live_clauses: &BTreeSet<trail::ClauseId>,
    ) -> ResolutionOutcome {
        let problem = ctx.problem;
        let trail = ctx.trail;
        let structure_store = ctx.structure;
        if depth == 0 {
            return explain::empty_resolution();
        }

        let entries = trail.entries();
        let min_current_idx = entries
            .iter()
            .position(|e| e.depth >= depth)
            .unwrap_or(entries.len());

        let mut premises: BTreeMap<(column::Id, domain::Side), i64> = BTreeMap::new();
        let mut scope = problem.validity();

        match seed {
            ConflictSeed::Clause(cid) => {
                let Some(clause) = clauses.get(cid) else {
                    return explain::empty_resolution();
                };
                scope = match scope.join(clause.validity) {
                    Some(v) => v,
                    None => return explain::empty_resolution(),
                };
                for &lit in clause.literals {
                    let Some(neg) = lit.negated_if_integer(problem) else {
                        return explain::empty_resolution();
                    };
                    explain::insert_premise(&mut premises, neg);
                }
            }
            ConflictSeed::Row(row_id) => {
                let Some(row_def) = problem.rows().get(row_id) else {
                    return explain::empty_resolution();
                };
                if !explain::explain_row_contradiction(row_def, problem, trail, &mut premises) {
                    return explain::empty_resolution();
                }
            }
            ConflictSeed::Premises(lits) => {
                for lit in lits {
                    explain::insert_premise(&mut premises, lit);
                }
            }
        }

        if premises.is_empty() || premises.len() > conflict::DEFAULT_MAX_WIDTH.saturating_mul(4) {
            return explain::empty_resolution();
        }

        let mut steps = 0_usize;
        let mut cursor = entries.len();
        let mut sim_boxes = trail.all_bounds().to_vec();
        let mut sim_origins = trail.all_origins().to_vec();
        let mut count_at_current = explain::count_at_current_depth(&premises, trail, depth);
        let mut has_continuous = explain::has_continuous_premise(&premises, problem);

        while cursor > 0
            && steps < conflict::MAX_RESOLUTION_STEPS
            && ((count_at_current > 1 && cursor > min_current_idx) || has_continuous)
        {
            cursor = cursor.saturating_sub(1);
            let Some(item) = entries.get(cursor).copied() else {
                break;
            };
            if let Some(slot) = sim_boxes.get_mut(item.column.slot()) {
                *slot = item.previous;
            }
            if let Some(slot) = sim_origins.get_mut(item.column.slot()) {
                *slot = item.previous_origin;
            }

            let item_is_integer = explain::is_integer_column(problem, item.column);
            // Only resolve past the current level or past a single UIP to eliminate continuous
            // premises that cannot be represented in discrete bound-disjunction clauses.
            if item_is_integer && (item.depth < depth || count_at_current <= 1) {
                continue;
            }

            let Some(&req_val) = premises.get(&(item.column, item.side)) else {
                continue;
            };
            if !explain::entry_establishes(&item, req_val) {
                continue;
            }

            // Cannot resolve past branching decisions or cutoff-only steps unless we have row/clause.
            let mut antecedent_premises: BTreeMap<(column::Id, domain::Side), i64> =
                BTreeMap::new();
            let resolved = match item.reason {
                trail::TrailReason::Propagation { row: r_id } => {
                    if let Some(r_def) = problem.rows().get(r_id) {
                        let integrality = if item_is_integer {
                            explain::TargetIntegrality::Integer
                        } else {
                            explain::TargetIntegrality::Continuous
                        };
                        explain::explain_row_implication(
                            problem,
                            r_def,
                            &sim_boxes,
                            &sim_origins,
                            explain::RowTarget {
                                column: item.column,
                                side: item.side,
                                value: req_val,
                                integrality,
                            },
                            &mut antecedent_premises,
                        )
                    } else {
                        false
                    }
                }
                trail::TrailReason::GubPropagation { link_index, .. } => {
                    if let Some(st) = structure_store
                        && let Some(link) = st
                            .gub_links
                            .records()
                            .get(usize::try_from(link_index).unwrap_or(usize::MAX))
                        && let Some(joined) = scope.join(link.validity)
                    {
                        let integrality = if item_is_integer {
                            explain::TargetIntegrality::Integer
                        } else {
                            explain::TargetIntegrality::Continuous
                        };
                        if explain::explain_gub_implication(
                            problem,
                            link,
                            &sim_boxes,
                            &sim_origins,
                            explain::RowTarget {
                                column: item.column,
                                side: item.side,
                                value: req_val,
                                integrality,
                            },
                            &mut antecedent_premises,
                        ) {
                            scope = joined;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
                trail::TrailReason::Clause { id: cid } => {
                    if item_is_integer
                        && let Some(clause) = clauses.get(cid)
                        && let Some(joined) = scope.join(clause.validity)
                    {
                        let mut all_negated = true;
                        for &lit in clause.literals {
                            if lit.column == item.column && lit.side == item.side {
                                continue;
                            }
                            if let Some(neg) = lit.negated_if_integer(problem) {
                                explain::insert_premise(&mut antecedent_premises, neg);
                            } else {
                                all_negated = false;
                                break;
                            }
                        }
                        if all_negated {
                            scope = joined;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
                trail::TrailReason::Symmetry | trail::TrailReason::Order => {
                    return explain::empty_resolution();
                }
                _ => false,
            };

            if !resolved {
                continue;
            }
            if let Some(joined) = scope.join(item.validity) {
                scope = joined;
            } else {
                return explain::empty_resolution();
            }
            if !scope.reach().holds_at(level) {
                return explain::empty_resolution();
            }

            premises.remove(&(item.column, item.side));
            for ((c, s), v) in antecedent_premises {
                explain::insert_premise(&mut premises, trail::Literal::new(c, s, v));
            }
            steps = steps.saturating_add(1);
            if premises.len() > conflict::DEFAULT_MAX_WIDTH.saturating_mul(4) {
                return explain::empty_resolution();
            }
            count_at_current = explain::count_at_current_depth(&premises, trail, depth);
            has_continuous = explain::has_continuous_premise(&premises, problem);
        }

        if premises.is_empty() || has_continuous {
            return explain::empty_resolution();
        }

        // Clause minimization over earlier-level premises using direct trail clause antecedents.
        if premises.len() > 1 && min_current_idx > 0 {
            let earlier_keys: Vec<(column::Id, domain::Side)> = premises
                .iter()
                .filter_map(|(&(c, s), &val)| {
                    (!explain::is_premise_at_current(c, s, val, trail, depth)).then_some((c, s))
                })
                .collect();
            let mut min_checks = 0_usize;
            for key in earlier_keys {
                if min_checks >= conflict::MAX_MINIMIZE_STEPS {
                    break;
                }
                min_checks = min_checks.saturating_add(1);
                let Some(val) = premises.get(&key).copied() else {
                    continue;
                };
                let ctx = explain::RedundancyCheck {
                    problem,
                    trail,
                    depth,
                    clauses,
                    premises: &premises,
                    level,
                };
                if explain::is_redundant_clause_premise(
                    trail::Literal::new(key.0, key.1, val),
                    ctx,
                    &mut scope,
                ) {
                    premises.remove(&key);
                }
            }
        }

        let earliest_sym = trail.earliest_symmetry_depth();
        let mut clause_lits = Vec::with_capacity(premises.len());
        let mut distinct_depths: BTreeSet<u32> = BTreeSet::new();
        let mut learned_columns = Vec::with_capacity(premises.len());
        for ((col, side), val) in premises {
            if explain::premise_tainted_by_symmetry(col, side, val, trail, earliest_sym) {
                return explain::empty_resolution();
            }
            let Some(neg) = trail::Literal::new(col, side, val).negated_if_integer(problem) else {
                return explain::empty_resolution();
            };
            clause_lits.push(neg);
            learned_columns.push(col);
            let p_depth = trail.premise_depth(col, side, val);
            if p_depth > 0 {
                distinct_depths.insert(p_depth);
            }
        }
        learned_columns.sort();
        learned_columns.dedup();

        let lbd = u16::try_from(distinct_depths.len().max(1)).unwrap_or(u16::MAX);
        let learned_clause = clauses.insert_with_lbd(clause_lits, lbd, scope, live_clauses);

        ResolutionOutcome {
            learned_clause,
            learned_columns,
            lbd,
            steps,
        }
    }

    /// Runs an exact `i128` single-sweep objective-cutoff tightening `c^T x <= cutoff_rhs`
    /// over `trail`.
    pub fn propagate_objective_cutoff(
        problem: &problem::MipProblem,
        active_level: level::Id,
        cutoff_rhs: i128,
        depth: u32,
        trail: &mut trail::DomainTrail,
        clock: &mut clock::WorkClock,
    ) -> trail::TightenOutcome {
        let Some(lvl) = problem.objectives().level(active_level) else {
            return trail::TightenOutcome::Unchanged;
        };
        let Some(obj) = problem.objectives().objective(lvl.objective()) else {
            return trail::TightenOutcome::Unchanged;
        };
        let Some(linear_cutoff) = cutoff_rhs.checked_sub(lvl.offset()) else {
            return trail::TightenOutcome::Unchanged;
        };
        let terms = obj.terms();
        let mut least = 0_i128;
        let mut scanned = 0_u64;
        for &(col, coeff) in terms {
            scanned = scanned.saturating_add(1);
            if coeff == 0 {
                continue;
            }
            let Some(b) = trail.bounds(col) else {
                clock.record(clock::CounterFamily::Propagation, scanned);
                return trail::TightenOutcome::Unchanged;
            };
            let (bound_val, exact) = if coeff > 0 {
                (b.lower(), trail.is_lower_exact(col))
            } else {
                (b.upper(), trail.is_upper_exact(col))
            };
            if !exact {
                clock.record(clock::CounterFamily::Propagation, scanned);
                return trail::TightenOutcome::Unchanged;
            }
            let Some(c_val) = i128::from(coeff).checked_mul(i128::from(bound_val)) else {
                clock.record(clock::CounterFamily::Propagation, scanned);
                return trail::TightenOutcome::Unchanged;
            };
            let Some(next) = least.checked_add(c_val) else {
                clock.record(clock::CounterFamily::Propagation, scanned);
                return trail::TightenOutcome::Unchanged;
            };
            least = next;
        }
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(terms.len()).unwrap_or(u64::MAX),
        );

        if least > linear_cutoff {
            return trail::TightenOutcome::Empty;
        }

        let scope = level::View::new(active_level, lvl.position()).at_cutoff();
        let mut any_tightened = false;

        for &(col, coeff) in terms {
            if coeff == 0 {
                continue;
            }
            let Some(col_def) = problem.columns().get(col) else {
                continue;
            };
            let Some(b) = trail.bounds(col) else {
                continue;
            };
            let min_term = if coeff > 0 {
                i128::from(coeff).saturating_mul(i128::from(b.lower()))
            } else {
                i128::from(coeff).saturating_mul(i128::from(b.upper()))
            };
            let Some(other_min) = least.checked_sub(min_term) else {
                continue;
            };
            let Some(room) = linear_cutoff.checked_sub(other_min) else {
                continue;
            };
            let is_int = col_def.integrality() == column::Integrality::Integer;

            if coeff > 0 {
                let c128 = i128::from(coeff);
                let new_ub = if is_int {
                    room.div_euclid(c128)
                } else {
                    let Some(ub) = checked_ceil_div_pos(room, c128) else {
                        continue;
                    };
                    ub
                };
                if let Ok(ub64) = i64::try_from(new_ub)
                    && domain::Bounds::admits(i128::from(ub64))
                {
                    match trail.tighten(
                        col,
                        domain::Side::Upper,
                        ub64,
                        depth,
                        trail::TrailReason::ObjectiveCutoff,
                        scope,
                    ) {
                        trail::TightenOutcome::Empty => return trail::TightenOutcome::Empty,
                        trail::TightenOutcome::Tightened => any_tightened = true,
                        trail::TightenOutcome::Unchanged => {}
                    }
                }
            } else {
                let Some(c128) = i128::from(coeff).checked_abs() else {
                    continue;
                };
                let new_lb = if is_int {
                    let Some(lb) = room.div_euclid(c128).checked_neg() else {
                        continue;
                    };
                    lb
                } else {
                    let Some(ceil_pos) = checked_ceil_div_pos(room, c128) else {
                        continue;
                    };
                    let Some(lb) = ceil_pos.checked_neg() else {
                        continue;
                    };
                    lb
                };
                if let Ok(lb64) = i64::try_from(new_lb)
                    && domain::Bounds::admits(i128::from(lb64))
                {
                    match trail.tighten(
                        col,
                        domain::Side::Lower,
                        lb64,
                        depth,
                        trail::TrailReason::ObjectiveCutoff,
                        scope,
                    ) {
                        trail::TightenOutcome::Empty => return trail::TightenOutcome::Empty,
                        trail::TightenOutcome::Tightened => any_tightened = true,
                        trail::TightenOutcome::Unchanged => {}
                    }
                }
            }
        }

        if any_tightened {
            trail::TightenOutcome::Tightened
        } else {
            trail::TightenOutcome::Unchanged
        }
    }
}

fn farkas_row_to_clause_lits_from_lp(
    row: &LearnedConflictRow,
    problem: &problem::MipProblem,
    lp: &lp_node::NodeLp,
    max_len: usize,
) -> Option<Vec<trail::Literal>> {
    farkas_row_to_clause_lits(row, problem, max_len, |col| {
        let sides = lp.col_bound_sides(col)?;
        let lo_orig = match sides.lower {
            lp_view::SideAuthority::Exact => trail::BoundOrigin::Exact,
            lp_view::SideAuthority::Steering | _ => trail::BoundOrigin::Steered,
        };
        let hi_orig = match sides.upper {
            lp_view::SideAuthority::Exact => trail::BoundOrigin::Exact,
            lp_view::SideAuthority::Steering | _ => trail::BoundOrigin::Steered,
        };
        Some((sides.bounds, trail::BoxOrigin::new(lo_orig, hi_orig)))
    })
}

fn farkas_row_to_clause_lits<F>(
    row: &LearnedConflictRow,
    problem: &problem::MipProblem,
    max_len: usize,
    mut query_bounds: F,
) -> Option<Vec<trail::Literal>>
where
    F: FnMut(column::Id) -> Option<(domain::Bounds, trail::BoxOrigin)>,
{
    if max_len == 0 || row.validity.region() != validity::Region::Global || row.terms.is_empty() {
        return None;
    }

    let mut min_act = 0_i128;
    let mut lits = Vec::with_capacity(row.terms.len().min(max_len));

    for &(col, coeff) in &row.terms {
        if coeff == 0 {
            continue;
        }
        let col_def = problem.columns().get(col)?;
        if col_def.integrality() != column::Integrality::Integer {
            return None;
        }
        let (bounds, origin) = query_bounds(col)?;
        if coeff > 0 {
            if origin.lower != trail::BoundOrigin::Exact {
                return None;
            }
            let lo = bounds.lower();
            let contrib = i128::from(coeff).checked_mul(i128::from(lo))?;
            min_act = min_act.checked_add(contrib)?;
            let at_root = col_def
                .lower()
                .finite()
                .is_some_and(|root_lo| lo <= root_lo);
            if !at_root {
                if lits.len() >= max_len {
                    return None;
                }
                lits.push(trail::Literal::new(
                    col,
                    domain::Side::Upper,
                    lo.checked_sub(1)?,
                ));
            }
        } else {
            if origin.upper != trail::BoundOrigin::Exact {
                return None;
            }
            let hi = bounds.upper();
            let contrib = i128::from(coeff).checked_mul(i128::from(hi))?;
            min_act = min_act.checked_add(contrib)?;
            let at_root = col_def
                .upper()
                .finite()
                .is_some_and(|root_hi| hi >= root_hi);
            if !at_root {
                if lits.len() >= max_len {
                    return None;
                }
                lits.push(trail::Literal::new(
                    col,
                    domain::Side::Lower,
                    hi.checked_add(1)?,
                ));
            }
        }
    }

    if min_act <= i128::from(row.upper) || lits.is_empty() {
        return None;
    }

    let norm = trail::normalize_disjunction(lits)?;
    if norm.is_empty() || norm.len() > max_len {
        return None;
    }

    Some(norm)
}

const fn checked_ceil_div_pos(num: i128, denom: i128) -> Option<i128> {
    if denom <= 0 {
        return None;
    }
    let q = num.div_euclid(denom);
    let r = num.rem_euclid(denom);
    if r > 0 { q.checked_add(1) } else { Some(q) }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::model::{builder, column, level};

    use crate::node::{learn, trail};

    #[test]
    fn objective_cutoff_propagation_handles_continuous_ceil_and_checked_subtraction() {
        let mut b = builder::Builder::new();
        let x_int = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let x_cont = b
            .add_column(column::Column::new(
                domain::Bounds::new(0, 10).unwrap(),
                column::Integrality::Continuous,
            ))
            .unwrap();
        let y_bin = b
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let z_cont_neg = b
            .add_column(column::Column::new(
                domain::Bounds::new(-10, 0).unwrap(),
                column::Integrality::Continuous,
            ))
            .unwrap();
        // 2*x_int + 3*x_cont - 4*y_bin - 3*z_cont_neg <= 1
        // min_term(y_bin) = -4 (from y_bin <= 1); min_term(z_cont_neg) = 0; -> least = -4.
        // With cutoff = 1: room(x_int) = 5 -> floor(5/2) = 2; room(x_cont) = 5 -> ceil(5/3) = 2.
        let obj = b
            .objective(vec![(x_int, 2), (x_cont, 3), (y_bin, -4), (z_cont_neg, -3)])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let mut tr = trail::DomainTrail::from_problem(&problem);
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out = learn::ConflictAnalyzer::propagate_objective_cutoff(
            &problem,
            level::Id::new(0),
            1,
            0,
            &mut tr,
            &mut clk,
        );
        assert_eq!(out, trail::TightenOutcome::Tightened);
        assert_eq!(tr.bounds(x_int).unwrap().upper(), 2);
        assert_eq!(tr.bounds(x_cont).unwrap().upper(), 2);

        // Extreme negative cutoff must not overflow when subtracting negative terms.
        let mut b2 = builder::Builder::new();
        let w = b2
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let obj2 = b2.objective(vec![(w, i64::MAX / 2)]).unwrap();
        b2.level(level::Level::new(
            obj2,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let p2 = b2.build();
        let mut tr2 = trail::DomainTrail::from_problem(&p2);
        let out2 = learn::ConflictAnalyzer::propagate_objective_cutoff(
            &p2,
            level::Id::new(0),
            i128::from(i64::MIN),
            0,
            &mut tr2,
            &mut clk,
        );
        assert_eq!(out2, trail::TightenOutcome::Empty);
    }

    #[test]
    fn objective_cutoff_propagation_negative_continuous_coeff_floors_lower_bound() {
        let mut b = builder::Builder::new();
        let x_cont = b
            .add_column(column::Column::new(
                domain::Bounds::new(-10, 10).unwrap(),
                column::Integrality::Continuous,
            ))
            .unwrap();
        // -3*x_cont <= -5 => x_cont >= 5/3 = 1.666..., so sound integer lower bound is floor(5/3) = 1.
        let obj = b.objective(vec![(x_cont, -3)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let p = b.build();
        let mut tr = trail::DomainTrail::from_problem(&p);
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out = learn::ConflictAnalyzer::propagate_objective_cutoff(
            &p,
            level::Id::new(0),
            -5,
            0,
            &mut tr,
            &mut clk,
        );
        assert_eq!(out, trail::TightenOutcome::Tightened);
        assert_eq!(tr.bounds(x_cont).unwrap().lower(), 1);
    }
}
