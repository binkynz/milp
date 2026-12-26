//! Conflict-graph indexing over structural cliques, binary packing bases, and implications.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::constraint;
use milp_core::space::validity;
use milp_model::kernel::{cut_proof as cp, structure};

use crate::env as separate;
use crate::exact::coarsen::unit_row;
use crate::vub;

#[derive(Clone, Copy, Debug)]
pub(super) struct ConflictEdge {
    pub(super) clique_idx: u32,
    pub(super) validity: validity::Validity,
}

#[derive(Clone, Debug)]
pub(super) struct IndexedClique {
    pub(super) members: Vec<structure::BinaryLiteral>,
    pub(super) rows: Vec<(cp::RowPremise, i128)>,
    /// Rows proving the unit packing row without rounding, empty when none do.
    pub(super) linear_rows: Vec<(cp::RowPremise, i128)>,
    pub(super) col_premises: Vec<(cp::ColumnPremise, i128)>,
    pub(super) divisor: i128,
    pub(super) validity: validity::Validity,
}

#[derive(Default)]
pub(super) struct ConflictAdj {
    pub(super) lit_to_cliques: BTreeMap<structure::BinaryLiteral, Vec<u32>>,
    pub(super) cliques: Vec<IndexedClique>,
}

impl ConflictAdj {
    pub(super) fn from_structure_and_bases(
        env: &separate::SeparationEnv<'_>,
        bases: separate::BaseSlices<'_>,
        work: &mut u64,
    ) -> Option<Self> {
        let mut out = Self::default();
        let budget = env.control.budget;
        let mut ingest = Ingest {
            env,
            bases,
            lookup: None,
            checks: unit_row::RowSideCache::new(env.model.problem, env.relaxation.col_sides),
        };

        // 1. Ingest cliques from `Structure::cliques` valid at `(env.scope.level, env.scope.lineage)`.
        for rec in env.model.structure.cliques.records() {
            if env.is_cancelled() {
                return None;
            }
            if *work >= budget {
                break;
            }
            *work = work.saturating_add(1);
            if rec.members.len() < 2 || !env.is_active(rec.validity) {
                continue;
            }
            let members: Vec<structure::BinaryLiteral> = rec
                .members
                .iter()
                .copied()
                .filter(|lit| env.is_binary(lit.column))
                .collect();
            if members.len() >= 2
                && let Some(indexed) = ingest.index(members, rec.support, rec.validity)
            {
                out.push_indexed_clique(indexed, work);
            }
        }

        // 2. Extract packing cliques (`len >= 2`) from binary bases (stripping fixed binaries and
        //    admitting weighted packings) before implication ingestion so base packing structure
        //    is never starved.
        for base in bases {
            if env.is_cancelled() {
                return None;
            }
            if *work >= budget {
                break;
            }
            if let Some(indexed) = extract_binary_packing(env, base, work) {
                out.push_indexed_clique(indexed, work);
            }
        }

        // 3. Ingest supported binary-to-binary implications from `Structure::implications`,
        //    skipping `support.is_none()` probing observations and capping work at <= 25% of
        //    round budget so Pass 2 lifting and Pass 3 odd cycles retain separation budget.
        let imp_budget = (*work).saturating_add(budget / 4).min(budget);
        for (idx, edge) in env.model.structure.implications.edges().iter().enumerate() {
            if env.is_cancelled() {
                return None;
            }
            if *work >= imp_budget {
                break;
            }
            if idx.is_multiple_of(16) {
                *work = work.saturating_add(1);
            }
            if edge.support.is_some()
                && env.is_active(edge.validity)
                && let Some(pair) = conflicting_pair(env, edge)
                && let Some(indexed) = ingest.index(pair.to_vec(), edge.support, edge.validity)
            {
                out.push_indexed_clique(indexed, work);
            }
        }

        Some(out)
    }

    pub(super) fn edge_rows(&self, edge: ConflictEdge) -> &[(cp::RowPremise, i128)] {
        self.cliques
            .get(usize::try_from(edge.clique_idx).unwrap_or(usize::MAX))
            .map_or(&[], |c| c.linear_rows.as_slice())
    }

    fn push_indexed_clique(&mut self, mut indexed: IndexedClique, work: &mut u64) {
        indexed.members.sort();
        indexed.members.dedup();
        if indexed.members.len() < 2 {
            return;
        }
        let Ok(clique_idx) = u32::try_from(self.cliques.len()) else {
            return;
        };
        *work = work
            .saturating_add(u64::try_from(indexed.members.len().div_ceil(8).max(1)).unwrap_or(1));
        for &lit in &indexed.members {
            self.lit_to_cliques.entry(lit).or_default().push(clique_idx);
        }
        self.cliques.push(indexed);
    }

    pub(super) fn edge_between(
        &self,
        u: structure::BinaryLiteral,
        v: structure::BinaryLiteral,
    ) -> Option<ConflictEdge> {
        if u.column == v.column {
            return None;
        }
        let cu = self.lit_to_cliques.get(&u)?;
        let cv = self.lit_to_cliques.get(&v)?;

        self.edge_between_slices(cu, cv)
    }

    pub(super) fn edge_between_slices(&self, cu: &[u32], cv: &[u32]) -> Option<ConflictEdge> {
        let mut i = 0_usize;
        let mut j = 0_usize;
        let mut fallback: Option<u32> = None;
        while let (Some(&ci), Some(&cj)) = (cu.get(i), cv.get(j)) {
            match ci.cmp(&cj) {
                Ordering::Less => i = i.saturating_add(1),
                Ordering::Greater => j = j.saturating_add(1),
                Ordering::Equal => {
                    if let Some(clique) = self.cliques.get(ci as usize) {
                        if !clique.linear_rows.is_empty() {
                            return Some(ConflictEdge {
                                clique_idx: ci,
                                validity: clique.validity,
                            });
                        }
                        if fallback.is_none() {
                            fallback = Some(ci);
                        }
                    }
                    i = i.saturating_add(1);
                    j = j.saturating_add(1);
                }
            }
        }

        fallback.and_then(|ci| {
            self.cliques.get(ci as usize).map(|clique| ConflictEdge {
                clique_idx: ci,
                validity: clique.validity,
            })
        })
    }
}

/// Attaches proof rows and validity to the cliques of the structure stores.
struct Ingest<'a> {
    env: &'a separate::SeparationEnv<'a>,
    bases: separate::BaseSlices<'a>,
    /// Bases by support row, built for the first clique that names one.
    lookup: Option<separate::SupportBaseLookup<'a>>,
    checks: unit_row::RowSideCache<'a>,
}

impl Ingest<'_> {
    fn index(
        &mut self,
        members: Vec<structure::BinaryLiteral>,
        support: Option<constraint::Id>,
        validity: validity::Validity,
    ) -> Option<IndexedClique> {
        let env = self.env;
        let mut scope =
            env.join_scope_unless_binary(validity, members.iter().map(|lit| lit.column))?;
        let mut rows = Vec::new();
        if let Some(support_id) = support {
            let bases = self.bases;
            let table = self.lookup.get_or_insert_with(|| {
                separate::SupportBaseLookup::new(env.model.problem.constraints().len(), bases)
            });
            if let Some((support_rows, row_validity)) =
                table.row_premises_from_support(env, support_id, &members)
                && let Some(joined) =
                    separate::join_validity(scope, row_validity, env.scope.lineage)
            {
                rows = support_rows;
                scope = joined;
            }
        }
        let is_linear = !rows.is_empty()
            && separate::clique_row(&members)
                .is_some_and(|(terms, upper)| self.checks.certifies(scope, &terms, upper, &rows));

        Some(IndexedClique {
            members,
            linear_rows: if is_linear { rows.clone() } else { Vec::new() },
            rows,
            col_premises: Vec::new(),
            divisor: 1,
            validity: scope,
        })
    }
}

/// The two binary literals that `edge` forbids from holding together.
fn conflicting_pair(
    env: &separate::SeparationEnv<'_>,
    edge: &structure::ImplicationEdge,
) -> Option<[structure::BinaryLiteral; 2]> {
    let (trigger, on_one) = separate::edge_implied_binary_trigger(edge)?;
    let implied = edge.implied;
    if implied.column == trigger || !env.is_binary(trigger) || !env.is_binary(implied.column) {
        return None;
    }
    let forbidden = match (implied.side, implied.value) {
        (domain::Side::Upper, 0) => structure::BinaryPolarity::One,
        (domain::Side::Lower, 1) => structure::BinaryPolarity::Zero,
        _ => return None,
    };
    let triggering = if on_one {
        structure::BinaryPolarity::One
    } else {
        structure::BinaryPolarity::Zero
    };

    Some([
        structure::BinaryLiteral::new(trigger, triggering),
        structure::BinaryLiteral::new(implied.column, forbidden),
    ])
}

fn extract_binary_packing(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    work: &mut u64,
) -> Option<IndexedClique> {
    if base.derivation.len() < 2 {
        return None;
    }
    let mut terms = Vec::with_capacity(base.derivation.len());
    let mut col_premises = Vec::new();
    let mut rhs = base.derivation.upper();
    let mut scope = base.validity;

    for (idx, (col, coeff)) in base.derivation.terms().enumerate() {
        if idx.is_multiple_of(16) {
            *work = work.saturating_add(1);
        }
        let weight = coeff.checked_abs()?;
        if let Some(value @ (0 | 1)) = env.fixed_value(col) {
            if value == 1 {
                rhs = rhs.checked_sub(coeff)?;
            }
            let needed_side = if coeff > 0 {
                domain::Side::Lower
            } else {
                domain::Side::Upper
            };
            if !separate::column_bound_is_global(env.model.problem, col, needed_side, value) {
                scope = env.join_scope(scope)?;
            }
            col_premises.push((cp::ColumnPremise::new(col, needed_side, value), weight));
            continue;
        }

        if !env.is_binary(col) {
            return None;
        }
        scope = env.join_scope_unless_binary(scope, std::iter::once(col))?;
        let polarity = if coeff > 0 {
            structure::BinaryPolarity::One
        } else {
            rhs = rhs.checked_add(weight)?;
            structure::BinaryPolarity::Zero
        };
        terms.push((structure::BinaryLiteral::new(col, polarity), weight));
    }

    let min_w = terms.iter().map(|&(_, weight)| weight).min()?;
    if terms.len() < 2 || min_w <= 0 || rhs < min_w {
        return None;
    }
    if rhs.checked_sub(min_w).is_none_or(|rem| rem >= min_w) {
        return None;
    }

    let mut members = Vec::with_capacity(terms.len());
    for (lit, weight) in terms {
        members.push(lit);
        if weight > min_w {
            let (side, val) = match lit.polarity {
                structure::BinaryPolarity::One => (domain::Side::Lower, 0),
                structure::BinaryPolarity::Zero => (domain::Side::Upper, 1),
            };
            col_premises.push((
                cp::ColumnPremise::new(lit.column, side, val),
                weight - min_w,
            ));
        }
    }

    Some(IndexedClique {
        members,
        rows: base.rows.clone(),
        linear_rows: if rhs == min_w {
            vub::divided_rows(&base.rows, min_w).unwrap_or_default()
        } else {
            Vec::new()
        },
        col_premises,
        divisor: min_w,
        validity: scope,
    })
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_model::kernel::{cut_proof as cp, structure};

    use crate::{env as separate, exact};

    #[test]
    fn extract_binary_packing_preserves_unscaled_axiom_value_when_dividing() {
        // 3*x0 + 3*x1 <= 3 has min_w = 3, needs_rounding = false, and unscaled axiom value = 3.
        let mut pb = builder::Builder::new();
        let x0 = pb.add_binary().expect("x0");
        let x1 = pb.add_binary().expect("x1");
        let r0 = pb
            .add_linear_domain(
                vec![(x0, 3), (x1, 3)],
                domain::Range::AtMost(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
        let prob = pb.build().expect("prob");
        let stores = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.6_f64, 0.6_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        );
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let base = bases.first().expect("packing base");
        let mut work = 0_u64;
        let clique = super::extract_binary_packing(&env, base, &mut work).expect("indexed clique");
        assert_eq!(clique.divisor, 3);
        assert_eq!(
            clique.linear_rows,
            vec![(cp::RowPremise::problem(r0, domain::Side::Upper, 3, 3), 1)]
        );
    }
}
