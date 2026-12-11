//! Implied-bound and generalized upper bound (GUB) clique cuts.
//!
//! Separates valid linear implied variable-bound cuts `x <= u_0 + sum_i (u_i - u_0) y_i` and
//! `x >= l_0 + sum_i (l_i - l_0) y_i` from two-variable base rows, registered VUB entries,
//! binary-to-bound implications, and binary cliques.
//!
//! # References
//!
//! - Karla L. Hoffman, Manfred W. Padberg (1991). Improving LP-representations of zero-one
//!   linear programs for branch-and-cut. Operations Research Letters 10(3):121-131.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;

use crate::cuts::{cut, exact, separate};
use crate::kernel::structure;

const MIN_VIOL: f64 = 1e-4;
const MAX_DYNAMISM: u128 = 1_000_000;

#[derive(Clone)]
struct VarBoundRelation {
    lit: structure::BinaryLiteral,
    lo_off: i128,
    hi_off: i128,
    rows: Vec<(cut::RowPremise, i128)>,
    cols: Vec<(cut::ColumnPremise, i128)>,
    validity: validity::Validity,
}

/// Separates implied variable-bound and clique-aggregated variable-bound cuts.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), 0);
    }

    let min_eff = env.control.settings.structural.min_efficacy.approximate();
    let min_viol = env
        .control
        .settings
        .structural
        .min_violation
        .approximate()
        .max(MIN_VIOL);
    let mut work = 0_u64;
    let mut cuts = Vec::new();
    let lookup = separate::SupportBaseLookup::new(env.model.problem.constraints().len(), bases);
    let build_budget = (env.control.budget / 2).max(1);

    let (vubs_by_var, vlbs_by_var) =
        collect_relations(env, bases, &lookup, build_budget, &mut work);
    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(cuts, work);
    }

    // 1. Direct strengthened implied variable bounds from binary implications & 2-var rows.
    for (col, rels) in &vubs_by_var {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        for rel in rels {
            work = work.saturating_add(2);
            if let Some(c) = try_direct_vub(env, *col, rel, min_viol, min_eff) {
                cuts.push(c);
            }
        }
    }
    for (col, rels) in &vlbs_by_var {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        for rel in rels {
            work = work.saturating_add(2);
            if let Some(c) = try_direct_vlb(env, *col, rel, min_viol, min_eff) {
                cuts.push(c);
            }
        }
    }

    // 2. Clique-aggregated GUB implied bounds (`sum_{m in Clique} x_m <= 1`).
    if work < env.control.budget && !env.is_cancelled() {
        let mut agg = CliqueImpliedCtx {
            lookup: &lookup,
            vubs: &vubs_by_var,
            min_viol,
            min_eff,
            work: &mut work,
            cuts: &mut cuts,
        };
        separate_clique_implied(env, &mut agg);
    }

    separate::SeparationResult::completed(cuts, work)
}

type RelationMap = BTreeMap<column::Id, Vec<VarBoundRelation>>;

fn collect_relations(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    lookup: &separate::SupportBaseLookup<'_>,
    build_budget: u64,
    work: &mut u64,
) -> (RelationMap, RelationMap) {
    let mut vubs: RelationMap = BTreeMap::new();
    let mut vlbs: RelationMap = BTreeMap::new();

    for vub in separate::iter_all_vubs(env.model.problem, env.vubs()) {
        if env.is_cancelled() || *work >= build_budget {
            return (vubs, vlbs);
        }
        *work = work.saturating_add(1);
        if vub.variable == vub.binary || vub.factor == 0 {
            continue;
        }
        if !structure::is_valid_at(vub.validity, env.scope.level, env.scope.lineage)
            || !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, vub.binary)
        {
            continue;
        }
        let Some((rows, row_val)) = separate::find_vub_row_premise(env, bases, *vub) else {
            continue;
        };
        let Some(val) = separate::join_validity(vub.validity, row_val, env.scope.lineage) else {
            continue;
        };
        let mut cols = Vec::new();
        separate::push_local_binary_premises(
            env.model.problem,
            vub.binary,
            vub.factor < 0,
            vub.factor.abs(),
            &mut cols,
        );
        let (lit, lo_off, hi_off) = if vub.factor > 0 {
            (
                structure::BinaryLiteral::new(vub.binary, structure::BinaryPolarity::One),
                vub.offset,
                vub.offset.saturating_add(vub.factor),
            )
        } else {
            (
                structure::BinaryLiteral::new(vub.binary, structure::BinaryPolarity::Zero),
                vub.offset.saturating_add(vub.factor),
                vub.offset,
            )
        };
        if hi_off > lo_off {
            vubs.entry(vub.variable)
                .or_default()
                .push(VarBoundRelation {
                    lit,
                    lo_off,
                    hi_off,
                    rows,
                    cols,
                    validity: val,
                });
        }
    }

    for edge in env.model.structure.implications.edges() {
        if env.is_cancelled() || *work >= build_budget {
            return (vubs, vlbs);
        }
        *work = work.saturating_add(1);
        if edge.trigger.column == edge.implied.column {
            continue;
        }
        if !structure::is_valid_at(edge.validity, env.scope.level, env.scope.lineage)
            || !separate::is_binary_column(
                env.model.problem,
                env.relaxation.col_sides,
                edge.trigger.column,
            )
        {
            continue;
        }
        let Some(support_id) = edge.support else {
            continue;
        };
        let Some((trig_col, trig_is_one)) = separate::edge_implied_binary_trigger(edge) else {
            continue;
        };
        let pol = if trig_is_one {
            structure::BinaryPolarity::One
        } else {
            structure::BinaryPolarity::Zero
        };
        let lit = structure::BinaryLiteral::new(trig_col, pol);
        let Some((rows, row_val)) = lookup.row_premises_from_support(env, support_id, &[lit])
        else {
            continue;
        };
        let Some(val) = separate::join_validity(edge.validity, row_val, env.scope.lineage) else {
            continue;
        };
        let Some(sides) = env.relaxation.col_sides.get(edge.implied.column.slot()) else {
            continue;
        };
        match edge.implied.side {
            domain::Side::Upper => {
                if let Some(hi) = sides.exact_upper()
                    && edge.implied.value < hi
                {
                    let neg_lit = lit.negated();
                    let cols = vec![(
                        cut::ColumnPremise::new(edge.implied.column, domain::Side::Upper, hi),
                        1,
                    )];
                    vubs.entry(edge.implied.column)
                        .or_default()
                        .push(VarBoundRelation {
                            lit: neg_lit,
                            lo_off: i128::from(edge.implied.value),
                            hi_off: i128::from(hi),
                            rows,
                            cols,
                            validity: val,
                        });
                }
            }
            domain::Side::Lower => {
                if let Some(lo) = sides.exact_lower()
                    && edge.implied.value > lo
                {
                    let cols = vec![(
                        cut::ColumnPremise::new(edge.implied.column, domain::Side::Lower, lo),
                        1,
                    )];
                    vlbs.entry(edge.implied.column)
                        .or_default()
                        .push(VarBoundRelation {
                            lit,
                            lo_off: i128::from(lo),
                            hi_off: i128::from(edge.implied.value),
                            rows,
                            cols,
                            validity: val,
                        });
                }
            }
        }
    }

    // Harvest 2-variable linear VUB/VLB rows from `bases`.
    for base in bases {
        if env.is_cancelled() || *work >= build_budget {
            return (vubs, vlbs);
        }
        *work = work.saturating_add(1);
        if base.derivation.len() != 2
            || !structure::is_valid_at(base.validity, env.scope.level, env.scope.lineage)
        {
            continue;
        }
        let mut it = base.derivation.terms();
        let (Some((c0, a0)), Some((c1, a1)), None) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let b0 = separate::is_binary_column(env.model.problem, env.relaxation.col_sides, c0);
        let b1 = separate::is_binary_column(env.model.problem, env.relaxation.col_sides, c1);
        let pairs = match (b0, b1) {
            (true, false) => [(c1, a1, c0, a0)].into_iter().take(1).collect::<Vec<_>>(),
            (false, true) => [(c0, a0, c1, a1)].into_iter().take(1).collect::<Vec<_>>(),
            (true, true) => vec![(c0, a0, c1, a1), (c1, a1, c0, a0)],
            (false, false) => continue,
        };
        for (var, a_var, bin, a_bin) in pairs {
            let Some(abs_var) = a_var.checked_abs() else {
                continue;
            };
            if abs_var == 0 || a_bin % abs_var != 0 || base.derivation.upper() % abs_var != 0 {
                continue;
            }
            let Some(rows) = separate::scale_vub_rows(&base.rows, abs_var) else {
                continue;
            };
            let mut cols = Vec::new();
            separate::push_local_binary_premises(env.model.problem, bin, false, 1, &mut cols);
            if a_var > 0 {
                let factor = -a_bin / abs_var;
                let offset = base.derivation.upper() / abs_var;
                if factor > 0 {
                    vubs.entry(var).or_default().push(VarBoundRelation {
                        lit: structure::BinaryLiteral::new(bin, structure::BinaryPolarity::One),
                        lo_off: offset,
                        hi_off: offset.saturating_add(factor),
                        rows,
                        cols,
                        validity: base.validity,
                    });
                } else if factor < 0 {
                    vubs.entry(var).or_default().push(VarBoundRelation {
                        lit: structure::BinaryLiteral::new(bin, structure::BinaryPolarity::Zero),
                        lo_off: offset.saturating_add(factor),
                        hi_off: offset,
                        rows,
                        cols,
                        validity: base.validity,
                    });
                }
            } else {
                let factor = a_bin / abs_var;
                let offset = -(base.derivation.upper() / abs_var);
                if factor > 0 {
                    vlbs.entry(var).or_default().push(VarBoundRelation {
                        lit: structure::BinaryLiteral::new(bin, structure::BinaryPolarity::One),
                        lo_off: offset,
                        hi_off: offset.saturating_add(factor),
                        rows,
                        cols,
                        validity: base.validity,
                    });
                } else if factor < 0 {
                    vlbs.entry(var).or_default().push(VarBoundRelation {
                        lit: structure::BinaryLiteral::new(bin, structure::BinaryPolarity::Zero),
                        lo_off: offset.saturating_add(factor),
                        hi_off: offset,
                        rows,
                        cols,
                        validity: base.validity,
                    });
                }
            }
        }
    }

    (vubs, vlbs)
}

fn try_direct_vub(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    rel: &VarBoundRelation,
    min_viol: f64,
    min_eff: f64,
) -> Option<cut::Cut> {
    let x_val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
    let y_val = separate::literal_value(rel.lit, env.relaxation.point);
    let cap = rel.hi_off.checked_sub(rel.lo_off)?;
    let lhs_val = x_val - (cap as f64) * y_val;
    if lhs_val <= (rel.lo_off as f64) + min_viol {
        return None;
    }
    let validity = separate::join_validity(rel.validity, env.scope.validity, env.scope.lineage)?;
    let ((bin_col, bin_coeff), bin_cnst) = separate::literal_restore(rel.lit, -cap)?;
    let upper = rel.lo_off.checked_sub(bin_cnst)?;
    let deriv = exact::Derivation::new(vec![(col, 1), (bin_col, bin_coeff)], upper)?;
    let proof = cut::CutProof::combined(
        validity,
        cut::CombinedProof::new(rel.rows.clone(), rel.cols.clone(), 1, cut::RoundMode::Exact),
    );
    let cut =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Implied, env, &[], proof)?;
    let ok_dyn = cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM);
    let eff = cut.efficacy(env.relaxation.point);

    (ok_dyn && eff.is_finite() && eff >= min_eff).then_some(cut)
}

fn try_direct_vlb(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    rel: &VarBoundRelation,
    min_viol: f64,
    min_eff: f64,
) -> Option<cut::Cut> {
    let x_val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
    let y_val = separate::literal_value(rel.lit, env.relaxation.point);
    let jump = rel.hi_off.checked_sub(rel.lo_off)?;
    let lhs_val = -x_val + (jump as f64) * y_val;
    if lhs_val <= -(rel.lo_off as f64) + min_viol {
        return None;
    }
    let validity = separate::join_validity(rel.validity, env.scope.validity, env.scope.lineage)?;
    let ((bin_col, bin_coeff), bin_cnst) = separate::literal_restore(rel.lit, jump)?;
    let upper = rel.lo_off.checked_neg()?.checked_sub(bin_cnst)?;
    let deriv = exact::Derivation::new(vec![(col, -1), (bin_col, bin_coeff)], upper)?;
    let proof = cut::CutProof::combined(
        validity,
        cut::CombinedProof::new(rel.rows.clone(), rel.cols.clone(), 1, cut::RoundMode::Exact),
    );
    let cut =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Implied, env, &[], proof)?;
    let ok_dyn = cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM);
    let eff = cut.efficacy(env.relaxation.point);

    (ok_dyn && eff.is_finite() && eff >= min_eff).then_some(cut)
}

struct CliqueImpliedCtx<'a> {
    lookup: &'a separate::SupportBaseLookup<'a>,
    vubs: &'a RelationMap,
    min_viol: f64,
    min_eff: f64,
    work: &'a mut u64,
    cuts: &'a mut Vec<cut::Cut>,
}

fn separate_clique_implied(env: &separate::SeparationEnv<'_>, ctx: &mut CliqueImpliedCtx<'_>) {
    let cliques = env.model.structure.cliques.records();
    if cliques.is_empty() {
        return;
    }
    for rec in cliques {
        if *ctx.work >= env.control.budget || env.is_cancelled() {
            break;
        }
        if rec.members.len() < 2
            || !structure::is_valid_at(rec.validity, env.scope.level, env.scope.lineage)
        {
            continue;
        }
        let Some(support_id) = rec.support else {
            continue;
        };
        let Some((clique_rows, clique_val)) =
            ctx.lookup
                .row_premises_from_support(env, support_id, &rec.members)
        else {
            continue;
        };
        let Some(base_val) =
            separate::join_validity(env.scope.validity, rec.validity, env.scope.lineage)
                .and_then(|v| separate::join_validity(v, clique_val, env.scope.lineage))
        else {
            continue;
        };
        for (&target_col, rels) in ctx.vubs {
            *ctx.work = ctx.work.saturating_add(4);
            let mut by_lit: BTreeMap<structure::BinaryLiteral, &VarBoundRelation> = BTreeMap::new();
            for rel in rels {
                by_lit.entry(rel.lit).or_insert(rel);
            }
            if by_lit.len() < 2 {
                continue;
            }
            let Some(sides) = env.relaxation.col_sides.get(target_col.slot()) else {
                continue;
            };
            let target = CliqueAnchorTarget {
                rec,
                clique_rows: &clique_rows,
                base_val,
                target_col,
            };
            if let Some(glob_lo) = sides.exact_lower() {
                emit_lower_anchored_clique_vub(env, &target, glob_lo, &by_lit, ctx);
            }
            if let Some(glob_hi) = sides.exact_upper() {
                emit_upper_anchored_clique_vub(env, &target, glob_hi, &by_lit, ctx);
            }
        }
    }
}

struct CliqueAnchorTarget<'a> {
    rec: &'a structure::CliqueRecord,
    clique_rows: &'a [(cut::RowPremise, i128)],
    base_val: validity::Validity,
    target_col: column::Id,
}

fn emit_lower_anchored_clique_vub(
    env: &separate::SeparationEnv<'_>,
    target: &CliqueAnchorTarget<'_>,
    glob_lo: i64,
    by_lit: &BTreeMap<structure::BinaryLiteral, &VarBoundRelation>,
    ctx: &mut CliqueImpliedCtx<'_>,
) {
    let mut matched: Vec<&VarBoundRelation> = Vec::new();
    for m in &target.rec.members {
        if let Some(rel) = by_lit.get(m)
            && rel.lo_off == i128::from(glob_lo)
        {
            matched.push(rel);
        }
    }
    if matched.len() < 2 {
        return;
    }
    let mut val = target.base_val;
    let mut all_rows = target.clique_rows.to_vec();
    let mut all_cols = Vec::new();
    let mut raw_terms: Vec<(column::Id, i128)> = vec![(target.target_col, 1)];
    let mut upper = i128::from(glob_lo);
    for rel in &matched {
        let Some(next_v) = separate::join_validity(val, rel.validity, env.scope.lineage) else {
            return;
        };
        val = next_v;
        all_rows.extend(rel.rows.iter().copied());
        all_cols.extend(rel.cols.iter().copied());
        let Some(cap) = rel.hi_off.checked_sub(i128::from(glob_lo)) else {
            return;
        };
        let Some(((bcol, bcoeff), bcnst)) = separate::literal_restore(rel.lit, -cap) else {
            return;
        };
        raw_terms.push((bcol, bcoeff));
        let Some(next_u) = upper.checked_sub(bcnst) else {
            return;
        };
        upper = next_u;
    }
    if let Some(deriv) = exact::Derivation::new(raw_terms, upper) {
        let proof = cut::CutProof::combined(
            val,
            cut::CombinedProof::new(all_rows, all_cols, 1, cut::RoundMode::Exact),
        );
        if let Some(cut) = separate::finalize_cut_with_fallback(
            &deriv,
            cut::SeparatorSlot::Implied,
            env,
            &[],
            proof,
        ) && cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM)
        {
            let viol = cut.activity(env.relaxation.point) - (cut.upper() as f64);
            let eff = cut.efficacy(env.relaxation.point);
            if viol.is_finite() && viol >= ctx.min_viol && eff.is_finite() && eff >= ctx.min_eff {
                ctx.cuts.push(cut);
            }
        }
    }
}

fn emit_upper_anchored_clique_vub(
    env: &separate::SeparationEnv<'_>,
    target: &CliqueAnchorTarget<'_>,
    glob_hi: i64,
    by_lit: &BTreeMap<structure::BinaryLiteral, &VarBoundRelation>,
    ctx: &mut CliqueImpliedCtx<'_>,
) {
    let mut matched: Vec<(structure::BinaryLiteral, &VarBoundRelation)> = Vec::new();
    for m in &target.rec.members {
        if let Some(rel) = by_lit.get(&m.negated())
            && rel.hi_off == i128::from(glob_hi)
            && rel.hi_off > rel.lo_off
        {
            matched.push((*m, rel));
        }
    }
    if matched.len() < 2 {
        return;
    }
    let Some((lit_a, rel_a)) = matched.first().copied() else {
        return;
    };
    let Some((lit_b, rel_b)) = matched.get(1).copied() else {
        return;
    };
    let Some(cap_a) = i128::from(glob_hi).checked_sub(rel_a.lo_off) else {
        return;
    };
    let Some(cap_b) = i128::from(glob_hi).checked_sub(rel_b.lo_off) else {
        return;
    };
    if cap_a <= 0 || cap_b <= 0 {
        return;
    }

    let Some(val) = separate::join_validity(target.base_val, rel_a.validity, env.scope.lineage)
        .and_then(|v| separate::join_validity(v, rel_b.validity, env.scope.lineage))
    else {
        return;
    };

    let Some(((col_a, coeff_a), cnst_a)) = separate::literal_restore(lit_a, cap_a) else {
        return;
    };
    let Some(((col_b, coeff_b), cnst_b)) = separate::literal_restore(lit_b, cap_b) else {
        return;
    };
    let Some(upper) = i128::from(glob_hi)
        .checked_sub(cnst_a)
        .and_then(|u| u.checked_sub(cnst_b))
    else {
        return;
    };
    let raw_terms = vec![(target.target_col, 1), (col_a, coeff_a), (col_b, coeff_b)];
    let Some(deriv) = exact::Derivation::new(raw_terms, upper) else {
        return;
    };

    // Disjunction splits on `lit_a.column`: `x <= 0` on arm 0, `x >= 1` on arm 1.
    let (prems_lit_zero, prems_lit_one) = {
        let mut p_zero = Vec::new();
        for &(rp, w) in &rel_b.rows {
            p_zero.push((cut::SplitPremise::Row(rp), w));
        }
        p_zero.push((cut::SplitPremise::Assumed, cap_a));

        let mut p_one = Vec::new();
        for &(rp, w) in &rel_a.rows {
            p_one.push((cut::SplitPremise::Row(rp), w));
        }
        for &(rp, w) in target.clique_rows {
            let Some(scaled) = cap_b.checked_mul(w) else {
                return;
            };
            p_one.push((cut::SplitPremise::Row(rp), scaled));
        }
        p_one.push((cut::SplitPremise::Assumed, cap_b));

        (p_zero, p_one)
    };
    let arms = match lit_a.polarity {
        structure::BinaryPolarity::One => [
            cut::SplitArm::new(1, prems_lit_zero),
            cut::SplitArm::new(1, prems_lit_one),
        ],
        structure::BinaryPolarity::Zero => [
            cut::SplitArm::new(1, prems_lit_one),
            cut::SplitArm::new(1, prems_lit_zero),
        ],
    };
    let proof = cut::CutProof::split(val, cut::SplitProof::new(vec![(lit_a.column, 1)], 0, arms));
    if let Some(cut) =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Implied, env, &[], proof)
        && cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM)
    {
        let viol = cut.activity(env.relaxation.point) - (cut.upper() as f64);
        let eff = cut.efficacy(env.relaxation.point);
        if viol.is_finite() && viol >= ctx.min_viol && eff.is_finite() && eff >= ctx.min_eff {
            ctx.cuts.push(cut);
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};

    use crate::cuts::{exact, implied, separate};
    use crate::kernel::{model, structure};

    #[test]
    fn implied_collect_relations_reads_env_vubs_for_both_structure_and_derived() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let bin = b.add_binary().unwrap();
        let cont = b.add_continuous(0, 100).unwrap();
        b.add_linear_domain(
            vec![(cont, 1), (bin, -10)],
            domain::Range::AtMost(0),
            tag(0),
        )
        .unwrap();
        b.add_level(
            objective::Sense::Minimize,
            [(cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let point = vec![0.3_f64, 3.0_f64];

        let env_struct = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let lookup = separate::SupportBaseLookup::new(prob.constraints().len(), &bases);
        let mut work_struct = 0_u64;
        let (vubs_struct, _) =
            implied::collect_relations(&env_struct, &[], &lookup, 1_000, &mut work_struct);
        assert_eq!(vubs_struct.get(&cont).map(Vec::len), Some(1));

        let empty_st = structure::Structure::new();
        let derived =
            separate::DerivedVubIndex::from_bases(&prob, &col_sides, prob.validity(), None, &bases);
        let env_derived = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &empty_st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived);
        let mut work_derived = 0_u64;
        let (vubs_derived, _) =
            implied::collect_relations(&env_derived, &[], &lookup, 1_000, &mut work_derived);
        assert_eq!(vubs_derived.get(&cont).map(Vec::len), Some(1));
    }
}
