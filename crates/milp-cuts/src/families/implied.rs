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

mod clique_vub;

mod gub_form;
mod relations;
use std::collections::BTreeMap;

use milp_core::problem::column;
use milp_model::kernel::{cut, cut_proof as pf, structure};

use self::clique_vub::{
    CliqueAnchorTarget, emit_lower_anchored_clique_vub, emit_upper_anchored_clique_vub,
};
use self::gub_form::emit_gub_link_cuts;
use self::relations::{RelationMap, VarBoundRelation, collect_relations};
use crate::env as separate;
use crate::exact;

const MIN_VIOL: f64 = 1e-5;
pub(super) const MAX_DYNAMISM: u128 = 1_000_000;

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
    let mut non_viol_seen = 0_usize;
    for (col, rels) in &vubs_by_var {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        for rel in rels {
            if !is_direct_vub_violated(env, *col, rel, min_viol) {
                non_viol_seen = non_viol_seen.saturating_add(1);
                if non_viol_seen.is_multiple_of(4) {
                    work = work.saturating_add(1);
                }
                continue;
            }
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
            if !is_direct_vlb_violated(env, *col, rel, min_viol) {
                non_viol_seen = non_viol_seen.saturating_add(1);
                if non_viol_seen.is_multiple_of(4) {
                    work = work.saturating_add(1);
                }
                continue;
            }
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

    // 3. Weighted GUB link epigraph and literal-elimination cuts over binary cliques.
    if work < env.control.budget && !env.is_cancelled() {
        emit_gub_link_cuts(env, min_viol, min_eff, &mut work, &mut cuts);
    }

    separate::SeparationResult::completed(cuts, work)
}

fn is_direct_vub_violated(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    rel: &VarBoundRelation,
    min_viol: f64,
) -> bool {
    let Some(cap) = rel.hi_off.checked_sub(rel.lo_off) else {
        return false;
    };
    let x_val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
    let y_val = separate::literal_value(rel.lit, env.relaxation.point);
    let lhs_val = x_val - (cap as f64) * y_val;

    lhs_val.is_finite() && lhs_val > (rel.lo_off as f64) + min_viol
}

fn is_direct_vlb_violated(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    rel: &VarBoundRelation,
    min_viol: f64,
) -> bool {
    let Some(jump) = rel.hi_off.checked_sub(rel.lo_off) else {
        return false;
    };
    let x_val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
    let y_val = separate::literal_value(rel.lit, env.relaxation.point);
    let lhs_val = -x_val + (jump as f64) * y_val;

    lhs_val.is_finite() && lhs_val > -(rel.lo_off as f64) + min_viol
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
    let deriv = exact::Derivation::raw_exact(vec![(col, 1), (bin_col, bin_coeff)], upper)?;
    let proof = pf::CutProof::combined(
        validity,
        pf::CombinedProof::new(rel.rows.clone(), rel.cols.clone(), 1, pf::RoundMode::Exact),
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
    let deriv = exact::Derivation::raw_exact(vec![(col, -1), (bin_col, bin_coeff)], upper)?;
    let proof = pf::CutProof::combined(
        validity,
        pf::CombinedProof::new(rel.rows.clone(), rel.cols.clone(), 1, pf::RoundMode::Exact),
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
    if cliques.is_empty() || ctx.vubs.is_empty() {
        return;
    }
    // Index VUB relations once per round by binary literal so each clique only inspects target
    // columns that actually share >= 2 literals with the clique.
    let mut col_by_lit: BTreeMap<structure::BinaryLiteral, Vec<(column::Id, &VarBoundRelation)>> =
        BTreeMap::new();
    let mut vubs_by_col_lit: BTreeMap<
        column::Id,
        BTreeMap<structure::BinaryLiteral, &VarBoundRelation>,
    > = BTreeMap::new();
    for (&target_col, rels) in ctx.vubs {
        let mut by_lit: BTreeMap<structure::BinaryLiteral, &VarBoundRelation> = BTreeMap::new();
        for rel in rels {
            by_lit.entry(rel.lit).or_insert(rel);
        }
        if by_lit.len() < 2 {
            continue;
        }
        for (&lit, &rel) in &by_lit {
            col_by_lit.entry(lit).or_default().push((target_col, rel));
        }
        vubs_by_col_lit.insert(target_col, by_lit);
    }
    if vubs_by_col_lit.is_empty() {
        return;
    }

    for rec in cliques {
        if *ctx.work >= env.control.budget || env.is_cancelled() {
            break;
        }
        *ctx.work = ctx
            .work
            .saturating_add(u64::try_from(rec.members.len().div_ceil(4).max(1)).unwrap_or(1));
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
        let mut hit_counts: BTreeMap<column::Id, usize> = BTreeMap::new();
        for &m in &rec.members {
            if let Some(hits) = col_by_lit.get(&m) {
                for &(target_col, _) in hits {
                    let count = hit_counts.entry(target_col).or_insert(0);
                    *count = count.saturating_add(1);
                }
            }
            if let Some(hits) = col_by_lit.get(&m.negated()) {
                for &(target_col, _) in hits {
                    let count = hit_counts.entry(target_col).or_insert(0);
                    *count = count.saturating_add(1);
                }
            }
        }
        for (target_col, hits) in hit_counts {
            if hits < 2 {
                continue;
            }
            *ctx.work = ctx.work.saturating_add(4);
            let Some(by_lit) = vubs_by_col_lit.get(&target_col) else {
                continue;
            };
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
                emit_lower_anchored_clique_vub(env, &target, glob_lo, by_lit, ctx);
            }
            if let Some(glob_hi) = sides.exact_upper() {
                emit_upper_anchored_clique_vub(env, &target, glob_hi, by_lit, ctx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::{model, structure, trail};
    use milp_model::policy;

    use crate::env as separate;
    use crate::exact;
    use crate::families::implied;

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
        let derived = crate::vub::DerivedVubIndex::from_bases(
            &prob,
            &col_sides,
            prob.validity(),
            None,
            &bases,
        );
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

    #[test]
    fn implied_emits_disaggregated_cut_from_supportless_edge_outside_vipr() {
        let mut b = builder::Builder::new();
        let bin = b.add_binary().unwrap();
        let cont = b.add_continuous(0, 100).unwrap();
        b.add_level(
            objective::Sense::Minimize,
            [(cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let mut st = structure::Structure::new();
        st.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::new(bin, domain::Side::Upper, 0),
            implied: trail::Literal::new(cont, domain::Side::Upper, 10),
            support: None,
            validity: prob.validity(),
        });
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides = Vec::new();
        let point = vec![0.5_f64, 60.0_f64];

        let env_std = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let res_std = implied::separate(&env_std, &[]);
        assert_eq!(res_std.cuts.len(), 1);
        assert_eq!(res_std.cuts.first().expect("one cut").upper(), 10);

        let env_vipr = env_std.with_certified(policy::CertifiedMode::Vipr);
        let res_vipr = implied::separate(&env_vipr, &[]);
        assert!(res_vipr.cuts.is_empty());
    }

    #[test]
    fn clique_implied_separates_when_individual_implications_are_not_violated() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let y0 = b.add_binary().unwrap();
        let y1 = b.add_binary().unwrap();
        let y2 = b.add_binary().unwrap();
        let x = b.add_continuous(0, 100).unwrap();
        let r_clique = b
            .add_linear_domain(
                vec![(y0, 1), (y1, 1), (y2, 1)],
                domain::Range::AtMost(1),
                tag(0),
            )
            .unwrap();
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let mut st = structure::Structure::new();
        st.cliques.insert(structure::CliqueRecord {
            members: vec![
                structure::BinaryLiteral::new(y0, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(y1, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(y2, structure::BinaryPolarity::One),
            ],
            sense: structure::CliqueSense::AtMostOne,
            support: Some(r_clique),
            validity: prob.validity(),
        });
        // Individual 2-var VUBs: y0 == 1 => x <= 10 (cut: x <= 100 - 90*y0), y1 == 1 => x <= 20 (cut: x <= 100 - 80*y1).
        // At point (y0=0.4, y1=0.4, y2=0.2, x=40):
        //   100 - 90*0.4 = 64 > 40 (NOT individually violated!)
        //   100 - 80*0.4 = 68 > 40 (NOT individually violated!)
        // Clique-aggregated: x <= 100 - 90*y0 - 80*y1 = 100 - 36 - 32 = 32 < 40 (VIOLATED!).
        st.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::new(y0, domain::Side::Lower, 1),
            implied: trail::Literal::new(x, domain::Side::Upper, 10),
            support: None,
            validity: prob.validity(),
        });
        st.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::new(y1, domain::Side::Lower, 1),
            implied: trail::Literal::new(x, domain::Side::Upper, 20),
            support: None,
            validity: prob.validity(),
        });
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
        let point = vec![0.4_f64, 0.4_f64, 0.2_f64, 40.0_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let res = implied::separate(&env, &bases);
        assert!(
            res.cuts
                .iter()
                .any(|c| c.efficacy(&point) > 1e-4 && c.terms().len() == 3),
            "expected clique-aggregated implied cut even when 2-var implications are individually satisfied: {:?}",
            res.cuts
        );
    }

    #[test]
    fn gub_link_emits_weighted_epigraph_and_integer_rounded_cuts() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let b0 = b.add_binary().unwrap();
        let b1 = b.add_binary().unwrap();
        let b2 = b.add_binary().unwrap();
        let y_assign = b.add_integer(0, 10).unwrap();
        let z_epi = b.add_continuous(0, 15).unwrap();

        b.add_linear_domain(
            vec![(b0, 1), (b1, 1), (b2, 1)],
            domain::Range::Equal(1),
            tag(0),
        )
        .unwrap();
        // 4*y_assign - 2*b0 - 3*b1 == 0 over {b0, b1, b2} => y_assign <= 0 and y_assign >= b0 + b1.
        b.add_linear_domain(
            vec![(y_assign, 4), (b0, -2), (b1, -3)],
            domain::Range::Equal(0),
            tag(1),
        )
        .unwrap();
        // z_epi - 12*b0 - 18*b1 >= 0 with z_epi <= 15 => b1 == 0 (or capped epigraph z_epi <= ...).
        // Let's test AtMostOne / capped upper form: 1*z_epi - 12*b0 - 18*b1 >= 0 => -z_epi + 12*b0 + 18*b1 <= 0
        // and z_epi >= 0 => min_cy for -z_epi is -15, so max(-z_epi) = 0, not capped.
        // Instead: z_epi <= 12*b0 + 18*b1 (z_epi - 12*b0 - 18*b1 <= 0) with z_epi <= 15 caps b1 term at 15!
        b.add_linear_domain(
            vec![(z_epi, 1), (b0, -12), (b1, -18)],
            domain::Range::AtMost(0),
            tag(2),
        )
        .unwrap();
        b.add_level(
            objective::Sense::Minimize,
            [(y_assign, 1), (z_epi, -1)],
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
        // Fractional point: b0 = 0.0, b1 = 0.9, b2 = 0.1, y_assign = 0.675, z_epi = 15.0.
        // At this point:
        // - `y_assign >= b0 + b1` (`-y_assign + b0 + b1 <= 0`): -0.675 + 0.9 = 0.225 > 0 (violated!)
        // - `z_epi <= 12*b0 + 15*b1`: 15.0 - 13.5 = 1.5 > 0 (violated!)
        let point = vec![0.0_f64, 0.9_f64, 0.1_f64, 0.675_f64, 15.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let res = implied::separate(&env, &[]);
        assert!(
            res.cuts.iter().any(|c| {
                c.terms().iter().any(|&(col, _)| col == y_assign) && c.efficacy(&point) > 1e-4
            }),
            "expected GUB integer-rounded cut on y_assign: {:?}",
            res.cuts
        );
        assert!(
            res.cuts.iter().any(|c| {
                c.terms().iter().any(|&(col, _)| col == z_epi) && c.efficacy(&point) > 1e-4
            }),
            "expected GUB upper-capped epigraph cut on z_epi: {:?}",
            res.cuts
        );
    }

    #[test]
    fn upper_anchored_clique_vub_generalizes_beyond_two_matched_members() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let y0 = b.add_binary().unwrap();
        let y1 = b.add_binary().unwrap();
        let y2 = b.add_binary().unwrap();
        let x = b.add_continuous(0, 100).unwrap();
        let r_clique = b
            .add_linear_domain(
                vec![(y0, 1), (y1, 1), (y2, 1)],
                domain::Range::AtMost(1),
                tag(0),
            )
            .unwrap();
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let mut st = structure::Structure::new();
        st.cliques.insert(structure::CliqueRecord {
            members: vec![
                structure::BinaryLiteral::new(y0, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(y1, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(y2, structure::BinaryPolarity::One),
            ],
            sense: structure::CliqueSense::AtMostOne,
            support: Some(r_clique),
            validity: prob.validity(),
        });
        // Three upper-anchored implications: yi == 1 => x <= 40 (so x + 60*(y0+y1+y2) <= 100).
        // At (y0=0.34, y1=0.33, y2=0.33, x=55): any 2-member cut gives x + 60*(y0+y1) <= 100
        // => 55 + 60*0.67 = 95.2 <= 100 (NOT violated!), whereas the 3-member cut gives
        // 55 + 60*1.0 = 115 > 100 (violated!).
        for y in [y0, y1, y2] {
            st.implications.insert(structure::ImplicationEdge {
                trigger: trail::Literal::new(y, domain::Side::Lower, 1),
                implied: trail::Literal::new(x, domain::Side::Upper, 40),
                support: None,
                validity: prob.validity(),
            });
        }
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = vec![0.34_f64, 0.33_f64, 0.33_f64, 55.0_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let res = implied::separate(&env, &bases);
        assert!(
            res.cuts
                .iter()
                .any(|c| c.terms().len() == 4 && c.efficacy(&point) > 1e-4),
            "expected 4-term (x + 3 binaries) upper-anchored clique VUB cut, got {:?}",
            res.cuts
        );
    }

    #[test]
    fn lower_anchored_clique_vub_emits_tight_bound_with_exact_split_proof() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let y0 = b.add_binary().unwrap();
        let y1 = b.add_binary().unwrap();
        let y2 = b.add_binary().unwrap();
        let x = b.add_continuous(0, 100).unwrap();
        let r_clique = b
            .add_linear_domain(
                vec![(y0, 1), (y1, 1), (y2, 1)],
                domain::Range::AtMost(1),
                tag(0),
            )
            .unwrap();
        let r_vub0 = b
            .add_linear_domain(vec![(x, 1), (y0, -10)], domain::Range::AtMost(0), tag(1))
            .unwrap();
        let r_vub1 = b
            .add_linear_domain(vec![(x, 1), (y1, -10)], domain::Range::AtMost(0), tag(2))
            .unwrap();
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let mut st = structure::Structure::new();
        st.cliques.insert(structure::CliqueRecord {
            members: vec![
                structure::BinaryLiteral::new(y0, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(y1, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(y2, structure::BinaryPolarity::One),
            ],
            sense: structure::CliqueSense::AtMostOne,
            support: Some(r_clique),
            validity: prob.validity(),
        });
        for (y, r) in [(y0, r_vub0), (y1, r_vub1)] {
            st.implications.insert(structure::ImplicationEdge {
                trigger: trail::Literal::new(y, domain::Side::Upper, 0),
                implied: trail::Literal::new(x, domain::Side::Upper, 0),
                support: Some(r),
                validity: prob.validity(),
            });
        }
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5_f64, 0.5_f64, 0.0_f64, 5.0_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_certified(policy::CertifiedMode::Vipr);
        let res = implied::separate(&env, &bases);
        let tight = res
            .cuts
            .iter()
            .find(|c| c.terms() == [(x, 1)] && c.upper() == 0)
            .expect("expected tight lower-anchored clique bound x <= 0");
        match &tight.proof().evidence {
            milp_model::kernel::cut_proof::ProofEvidence::Split(sp) => {
                assert!(
                    sp.arms[1].premises.iter().any(|(p, _)| matches!(
                        p,
                        milp_model::kernel::cut_proof::SplitPremise::Column(cp)
                            if cp.column == y2
                                && cp.side == domain::Side::Lower
                                && cp.value == 0
                    )),
                    "split arm must cancel extra clique member y2 with lower bound 0"
                );
            }
            other => panic!("expected SplitProof for x <= 0, got {other:?}"),
        }
    }

    #[test]
    fn upper_pair_split_cut_cancels_extra_clique_members() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let y0 = b.add_binary().unwrap();
        let y1 = b.add_binary().unwrap();
        let y2 = b.add_binary().unwrap();
        let x = b.add_continuous(0, 100).unwrap();
        let r_clique = b
            .add_linear_domain(
                vec![(y0, 1), (y1, 1), (y2, 1)],
                domain::Range::AtMost(1),
                tag(0),
            )
            .unwrap();
        let r_u0 = b
            .add_linear_domain(vec![(x, 1), (y0, 60)], domain::Range::AtMost(100), tag(1))
            .unwrap();
        let r_u1 = b
            .add_linear_domain(vec![(x, 1), (y1, 60)], domain::Range::AtMost(100), tag(2))
            .unwrap();
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let mut st = structure::Structure::new();
        st.cliques.insert(structure::CliqueRecord {
            members: vec![
                structure::BinaryLiteral::new(y0, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(y1, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(y2, structure::BinaryPolarity::One),
            ],
            sense: structure::CliqueSense::AtMostOne,
            support: Some(r_clique),
            validity: prob.validity(),
        });
        for (y, r) in [(y0, r_u0), (y1, r_u1)] {
            st.implications.insert(structure::ImplicationEdge {
                trigger: trail::Literal::new(y, domain::Side::Lower, 1),
                implied: trail::Literal::new(x, domain::Side::Upper, 40),
                support: Some(r),
                validity: prob.validity(),
            });
        }
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5_f64, 0.5_f64, 0.0_f64, 55.0_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_certified(policy::CertifiedMode::Vipr);
        let res = implied::separate(&env, &bases);
        let split_cut = res
            .cuts
            .iter()
            .find(|c| {
                matches!(
                    c.proof().evidence,
                    milp_model::kernel::cut_proof::ProofEvidence::Split(_)
                ) && c.terms().len() == 3
            })
            .expect("expected 3-term pair split cut");
        if let milp_model::kernel::cut_proof::ProofEvidence::Split(sp) = &split_cut.proof().evidence
        {
            assert!(
                sp.arms[1].premises.iter().any(|(p, _)| matches!(
                    p,
                    milp_model::kernel::cut_proof::SplitPremise::Column(cp)
                        if cp.column == y2 && cp.side == domain::Side::Lower && cp.value == 0
                )),
                "pair split arm must cancel extra clique member y2 with lower bound 0"
            );
        }
    }

    #[test]
    fn negative_target_gub_link_uses_uninverted_row_premise_sides() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let y0 = b.add_binary().unwrap();
        let y1 = b.add_binary().unwrap();
        let x = b.add_integer(0, 10).unwrap();
        let r_clique = b
            .add_linear_domain(vec![(y0, 1), (y1, 1)], domain::Range::AtMost(1), tag(0))
            .unwrap();
        // `-2*x + 5*y0 + 3*y1 <= 2` (`a_x < 0`, `Side::Upper`).
        let r_link = b
            .add_linear_domain(
                vec![(x, -2), (y0, 5), (y1, 3)],
                domain::Range::AtMost(2),
                tag(1),
            )
            .unwrap();
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let mut st = structure::Structure::new();
        st.cliques.insert(structure::CliqueRecord {
            members: vec![
                structure::BinaryLiteral::new(y0, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(y1, structure::BinaryPolarity::One),
            ],
            sense: structure::CliqueSense::AtMostOne,
            support: Some(r_clique),
            validity: prob.validity(),
        });
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.6_f64, 0.4_f64, 1.1_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let res = implied::separate(&env, &[]);
        for c in &res.cuts {
            if let milp_model::kernel::cut_proof::ProofEvidence::Combined(comb) =
                &c.proof().evidence
            {
                for &(rp, _) in &comb.rows {
                    if let milp_model::kernel::cut_proof::RowPremise::Problem {
                        constraint,
                        side,
                        ..
                    } = rp
                        && constraint == r_link
                    {
                        assert_eq!(
                            side,
                            domain::Side::Upper,
                            "AtMost link row must carry Side::Upper even when target coeff < 0"
                        );
                    }
                }
            }
        }
    }
}
