//! Conflict-graph indexing over structural cliques, binary packing bases, and implications.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::space::validity;
use milp_model::kernel::{cut_proof as cp, structure};

use crate::env as separate;
use crate::exact::coarsen::unit_row;

#[derive(Clone, Copy, Debug)]
pub(super) struct ConflictEdge {
    pub(super) clique_idx: u32,
    pub(super) validity: validity::Validity,
}

#[derive(Clone, Debug)]
pub(super) struct IndexedClique {
    pub(super) members: Vec<structure::BinaryLiteral>,
    pub(super) rows: Vec<(cp::RowPremise, i128)>,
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
        bases: &[separate::BaseInequality],
        work: &mut u64,
    ) -> Option<Self> {
        let mut out = Self::default();
        let budget = env.control.budget;
        let mut lookup: Option<separate::SupportBaseLookup<'_>> = None;
        let mut checks = unit_row::RowSideCache::new(env.model.problem, env.relaxation.col_sides);

        // 1. Ingest cliques from `Structure::cliques` valid at `(env.scope.level, env.scope.lineage)`.
        for rec in env.model.structure.cliques.records() {
            if env.is_cancelled() {
                return None;
            }
            if *work >= budget {
                break;
            }
            *work = work.saturating_add(1);
            if rec.members.len() < 2
                || !structure::is_valid_at(rec.validity, env.scope.level, env.scope.lineage)
            {
                continue;
            }
            let valid_members: Vec<structure::BinaryLiteral> = rec
                .members
                .iter()
                .copied()
                .filter(|lit| {
                    separate::is_binary_column(
                        env.model.problem,
                        env.relaxation.col_sides,
                        lit.column,
                    )
                })
                .collect();
            if valid_members.len() < 2 {
                continue;
            }
            let mut scope = rec.validity;
            if !valid_members
                .iter()
                .all(|lit| separate::is_global_binary_column(env.model.problem, lit.column))
            {
                let Some(joined) =
                    separate::join_validity(scope, env.scope.validity, env.scope.lineage)
                else {
                    continue;
                };
                scope = joined;
            }
            let mut rows = Vec::new();
            if let Some(support_id) = rec.support {
                let table = lookup.get_or_insert_with(|| {
                    separate::SupportBaseLookup::new(env.model.problem.constraints().len(), bases)
                });
                if let Some((sr_rows, sr_val)) =
                    table.row_premises_from_support(env, support_id, &valid_members)
                    && let Some(joined) = separate::join_validity(scope, sr_val, env.scope.lineage)
                {
                    rows = sr_rows;
                    scope = joined;
                }
            }
            out.add_clique(&mut checks, valid_members, rows, scope, work);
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
            if base.derivation.len() < 2 {
                continue;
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
            if edge.support.is_none()
                || !structure::is_valid_at(edge.validity, env.scope.level, env.scope.lineage)
            {
                continue;
            }
            let Some((trig_col, trig_on_one)) = separate::edge_implied_binary_trigger(edge) else {
                continue;
            };
            let imp = edge.implied;
            if imp.column == trig_col
                || !separate::is_binary_column(
                    env.model.problem,
                    env.relaxation.col_sides,
                    trig_col,
                )
                || !separate::is_binary_column(
                    env.model.problem,
                    env.relaxation.col_sides,
                    imp.column,
                )
            {
                continue;
            }
            let forbidden_other = match (imp.side, imp.value) {
                (domain::Side::Upper, 0) => Some(structure::BinaryPolarity::One),
                (domain::Side::Lower, 1) => Some(structure::BinaryPolarity::Zero),
                _ => None,
            };
            let Some(pol_other) = forbidden_other else {
                continue;
            };
            let pol_ant = if trig_on_one {
                structure::BinaryPolarity::One
            } else {
                structure::BinaryPolarity::Zero
            };
            let pair = vec![
                structure::BinaryLiteral::new(trig_col, pol_ant),
                structure::BinaryLiteral::new(imp.column, pol_other),
            ];
            let mut scope = edge.validity;
            if !pair
                .iter()
                .all(|lit| separate::is_global_binary_column(env.model.problem, lit.column))
            {
                let Some(joined) =
                    separate::join_validity(scope, env.scope.validity, env.scope.lineage)
                else {
                    continue;
                };
                scope = joined;
            }
            let mut rows = Vec::new();
            if let Some(support_id) = edge.support {
                let table = lookup.get_or_insert_with(|| {
                    separate::SupportBaseLookup::new(env.model.problem.constraints().len(), bases)
                });
                if let Some((sr_rows, sr_val)) =
                    table.row_premises_from_support(env, support_id, &pair)
                    && let Some(joined) = separate::join_validity(scope, sr_val, env.scope.lineage)
                {
                    rows = sr_rows;
                    scope = joined;
                }
            }
            out.add_clique(&mut checks, pair, rows, scope, work);
        }

        Some(out)
    }

    pub(super) fn edge_rows(&self, edge: ConflictEdge) -> &[(cp::RowPremise, i128)] {
        self.cliques
            .get(usize::try_from(edge.clique_idx).unwrap_or(usize::MAX))
            .map_or(&[], |c| c.linear_rows.as_slice())
    }

    fn add_clique(
        &mut self,
        checks: &mut unit_row::RowSideCache<'_>,
        members: Vec<structure::BinaryLiteral>,
        rows: Vec<(cp::RowPremise, i128)>,
        scope: validity::Validity,
        work: &mut u64,
    ) {
        let linear_rows =
            if !rows.is_empty() && clique_rows_exact_unit(checks, &members, &rows, scope) {
                rows.clone()
            } else {
                Vec::new()
            };
        self.push_indexed_clique(
            IndexedClique {
                members,
                rows,
                linear_rows,
                col_premises: Vec::new(),
                divisor: 1,
                validity: scope,
            },
            work,
        );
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

fn clique_rows_exact_unit(
    checks: &mut unit_row::RowSideCache<'_>,
    members: &[structure::BinaryLiteral],
    rows: &[(cp::RowPremise, i128)],
    scope: validity::Validity,
) -> bool {
    let mut terms = Vec::with_capacity(members.len());
    let mut upper = 1_i128;
    for &lit in members {
        let Some((term, cnst)) = separate::literal_restore(lit, 1) else {
            return false;
        };
        let Some(next_u) = upper.checked_sub(cnst) else {
            return false;
        };
        upper = next_u;
        terms.push(term);
    }

    checks.certifies(scope, &terms, upper, rows)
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
    let mut min_w = i128::MAX;

    for (idx, (col, coeff)) in base.derivation.terms().enumerate() {
        if idx.is_multiple_of(16) {
            *work = work.saturating_add(1);
        }
        let sides = env.relaxation.col_sides.get(col.slot())?;
        if let (Some(lo), Some(hi)) = (sides.exact_lower(), sides.exact_upper())
            && lo == hi
            && (lo == 0 || lo == 1)
        {
            if lo == 1 {
                rhs = rhs.checked_sub(coeff)?;
            }
            let (needed_side, weight) = if coeff > 0 {
                (domain::Side::Lower, coeff)
            } else {
                (domain::Side::Upper, coeff.checked_neg()?)
            };
            if !separate::column_bound_is_global(env.model.problem, col, needed_side, lo) {
                scope = separate::join_validity(scope, env.scope.validity, env.scope.lineage)?;
            }
            col_premises.push((cp::ColumnPremise::new(col, needed_side, lo), weight));
            continue;
        }

        if !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col) {
            return None;
        }
        if !separate::is_global_binary_column(env.model.problem, col) {
            scope = separate::join_validity(scope, env.scope.validity, env.scope.lineage)?;
        }
        let (lit, w) = if coeff > 0 {
            (
                structure::BinaryLiteral::new(col, structure::BinaryPolarity::One),
                coeff,
            )
        } else {
            let abs_c = coeff.checked_neg()?;
            rhs = rhs.checked_add(abs_c)?;
            (
                structure::BinaryLiteral::new(col, structure::BinaryPolarity::Zero),
                abs_c,
            )
        };
        min_w = min_w.min(w);
        terms.push((lit, w));
    }

    if terms.len() < 2 || min_w <= 0 || rhs < min_w {
        return None;
    }
    if rhs.checked_sub(min_w).is_none_or(|rem| rem >= min_w) {
        return None;
    }

    let mut members = Vec::with_capacity(terms.len());
    for (lit, w) in terms {
        members.push(lit);
        if w > min_w {
            let excess = w - min_w;
            let (side, val) = match lit.polarity {
                structure::BinaryPolarity::One => (domain::Side::Lower, 0),
                structure::BinaryPolarity::Zero => (domain::Side::Upper, 1),
            };
            col_premises.push((cp::ColumnPremise::new(lit.column, side, val), excess));
        }
    }

    let needs_rounding = rhs > min_w;
    let linear_rows = if !needs_rounding {
        if min_w == 1 {
            base.rows.clone()
        } else if let [
            (
                cp::RowPremise::Problem {
                    constraint,
                    side,
                    divisor: 1,
                    value,
                },
                1,
            ),
        ] = base.rows.as_slice()
            && let Ok(div_i64) = i64::try_from(min_w)
        {
            vec![(
                cp::RowPremise::problem(*constraint, *side, div_i64, *value),
                1,
            )]
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    Some(IndexedClique {
        members,
        rows: base.rows.clone(),
        linear_rows,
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
