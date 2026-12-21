//! Lower- and upper-anchored clique variable-bound cut emission with exact split proofs.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::{cut, cut_proof as pf, structure};

use crate::env as separate;
use crate::exact;

pub(super) struct CliqueAnchorTarget<'a> {
    pub(super) rec: &'a structure::CliqueRecord,
    pub(super) clique_rows: &'a [(pf::RowPremise, i128)],
    pub(super) base_val: validity::Validity,
    pub(super) target_col: column::Id,
}

fn vub_rows_exact_linear(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    rel: &super::relations::VarBoundRelation,
    scope: validity::Validity,
) -> bool {
    let Some(cap) = rel.hi_off.checked_sub(rel.lo_off) else {
        return false;
    };
    let Some(neg_cap) = cap.checked_neg() else {
        return false;
    };
    let Some(((bin_col, bin_coeff), bin_cnst)) = separate::literal_restore(rel.lit, neg_cap) else {
        return false;
    };
    let Some(upper) = rel.lo_off.checked_sub(bin_cnst) else {
        return false;
    };
    let comb = pf::CombinedProof::new(rel.rows.clone(), rel.cols.clone(), 1, pf::RoundMode::Exact);
    exact::coarsen::is_combined_proof_certifiable(
        env.model.problem,
        env.relaxation.col_sides,
        scope,
        &[(col, 1), (bin_col, bin_coeff)],
        upper,
        &comb,
    )
}

fn clique_rows_exact_linear(
    env: &separate::SeparationEnv<'_>,
    members: &[structure::BinaryLiteral],
    rows: &[(pf::RowPremise, i128)],
    scope: validity::Validity,
) -> bool {
    if rows.is_empty() {
        return false;
    }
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
    let comb = pf::CombinedProof::new(rows.to_vec(), Vec::new(), 1, pf::RoundMode::Exact);
    exact::coarsen::is_combined_proof_certifiable(
        env.model.problem,
        env.relaxation.col_sides,
        scope,
        &terms,
        upper,
        &comb,
    )
}

fn push_clique_other_member_bounds(
    members: &[structure::BinaryLiteral],
    lit_a: structure::BinaryLiteral,
    lit_b: structure::BinaryLiteral,
    weight: i128,
    out: &mut Vec<(pf::SplitPremise, i128)>,
) {
    for &m in members {
        if m == lit_a || m == lit_b {
            continue;
        }
        let cp = match m.polarity {
            structure::BinaryPolarity::One => {
                pf::ColumnPremise::new(m.column, domain::Side::Lower, 0)
            }
            structure::BinaryPolarity::Zero => {
                pf::ColumnPremise::new(m.column, domain::Side::Upper, 1)
            }
        };
        out.push((pf::SplitPremise::Column(cp), weight));
    }
}

pub(super) fn emit_lower_anchored_clique_vub(
    env: &separate::SeparationEnv<'_>,
    target: &CliqueAnchorTarget<'_>,
    glob_lo: i64,
    by_lit: &BTreeMap<structure::BinaryLiteral, &super::relations::VarBoundRelation>,
    ctx: &mut super::CliqueImpliedCtx<'_>,
) {
    let mut matched: Vec<&super::relations::VarBoundRelation> = Vec::new();
    for m in &target.rec.members {
        if let Some(rel) = by_lit.get(m)
            && rel.lo_off == i128::from(glob_lo)
        {
            matched.push(rel);
        }
    }
    let (Some(&rel_a), Some(&rel_b)) = (matched.first(), matched.get(1)) else {
        return;
    };
    let Some(cap_a) = rel_a.hi_off.checked_sub(i128::from(glob_lo)) else {
        return;
    };
    let Some(cap_b) = rel_b.hi_off.checked_sub(i128::from(glob_lo)) else {
        return;
    };
    let Some(deriv) =
        exact::Derivation::raw_exact(vec![(target.target_col, 1)], i128::from(glob_lo))
    else {
        return;
    };
    let proof = if cap_a == 0 {
        let Some(val) = separate::join_validity(target.base_val, rel_a.validity, env.scope.lineage)
        else {
            return;
        };
        rel_a.to_cut_proof(val)
    } else if cap_b == 0 {
        let Some(val) = separate::join_validity(target.base_val, rel_b.validity, env.scope.lineage)
        else {
            return;
        };
        rel_b.to_cut_proof(val)
    } else if cap_a > 0 && cap_b > 0 {
        let Some(val) = separate::join_validity(target.base_val, rel_a.validity, env.scope.lineage)
            .and_then(|v| separate::join_validity(v, rel_b.validity, env.scope.lineage))
        else {
            return;
        };
        if env.is_certified_vipr()
            && (!vub_rows_exact_linear(env, target.target_col, rel_a, val)
                || !vub_rows_exact_linear(env, target.target_col, rel_b, val)
                || !clique_rows_exact_linear(env, &target.rec.members, target.clique_rows, val))
        {
            return;
        }
        let mut p_zero: Vec<_> = rel_a
            .rows
            .iter()
            .map(|&(rp, w)| (pf::SplitPremise::Row(rp), w))
            .collect();
        p_zero.extend(
            rel_a
                .cols
                .iter()
                .map(|&(cp, w)| (pf::SplitPremise::Column(cp), w)),
        );
        p_zero.push((pf::SplitPremise::Assumed, cap_a));
        let mut p_one: Vec<_> = rel_b
            .rows
            .iter()
            .map(|&(rp, w)| (pf::SplitPremise::Row(rp), w))
            .collect();
        p_one.extend(
            rel_b
                .cols
                .iter()
                .map(|&(cp, w)| (pf::SplitPremise::Column(cp), w)),
        );
        for &(rp, w) in target.clique_rows {
            let Some(scaled) = cap_b.checked_mul(w) else {
                return;
            };
            p_one.push((pf::SplitPremise::Row(rp), scaled));
        }
        push_clique_other_member_bounds(
            &target.rec.members,
            rel_a.lit,
            rel_b.lit,
            cap_b,
            &mut p_one,
        );
        p_one.push((pf::SplitPremise::Assumed, cap_b));
        let arms = match rel_a.lit.polarity {
            structure::BinaryPolarity::One => {
                [pf::SplitArm::new(1, p_zero), pf::SplitArm::new(1, p_one)]
            }
            structure::BinaryPolarity::Zero => {
                [pf::SplitArm::new(1, p_one), pf::SplitArm::new(1, p_zero)]
            }
        };
        pf::CutProof::split(
            val,
            pf::SplitProof::new(vec![(rel_a.lit.column, 1)], 0, arms),
        )
    } else {
        return;
    };
    if let Some(cut) =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Implied, env, &[], proof)
        && cut.dynamism().is_some_and(|d| d <= super::MAX_DYNAMISM)
    {
        let viol = cut.activity(env.relaxation.point) - (cut.upper() as f64);
        let eff = cut.efficacy(env.relaxation.point);
        if viol.is_finite() && viol >= ctx.min_viol && eff.is_finite() && eff >= ctx.min_eff {
            ctx.cuts.push(cut);
        }
    }
}

pub(super) fn emit_upper_anchored_clique_vub(
    env: &separate::SeparationEnv<'_>,
    target: &CliqueAnchorTarget<'_>,
    glob_hi: i64,
    by_lit: &BTreeMap<structure::BinaryLiteral, &super::relations::VarBoundRelation>,
    ctx: &mut super::CliqueImpliedCtx<'_>,
) {
    let mut matched: Vec<(
        structure::BinaryLiteral,
        &super::relations::VarBoundRelation,
        i128,
    )> = Vec::new();
    for m in &target.rec.members {
        if let Some(rel) = by_lit.get(&m.negated())
            && rel.hi_off == i128::from(glob_hi)
            && rel.hi_off > rel.lo_off
            && let Some(cap) = i128::from(glob_hi).checked_sub(rel.lo_off)
            && cap > 0
        {
            matched.push((*m, rel, cap));
        }
    }
    if matched.len() < 2 {
        return;
    }

    if matched.len() >= 3 && !env.is_certified_vipr() {
        let mut val = target.base_val;
        let mut all_rows = target.clique_rows.to_vec();
        let mut all_cols = Vec::new();
        let mut raw_terms: Vec<(column::Id, i128)> = vec![(target.target_col, 1)];
        let mut upper = i128::from(glob_hi);
        let mut ok = true;
        for &(lit, rel, cap) in &matched {
            let Some(next_v) = separate::join_validity(val, rel.validity, env.scope.lineage) else {
                ok = false;
                break;
            };
            val = next_v;
            all_rows.extend(rel.rows.iter().copied());
            all_cols.extend(rel.cols.iter().copied());
            let Some(((col, coeff), cnst)) = separate::literal_restore(lit, cap) else {
                ok = false;
                break;
            };
            let Some(next_u) = upper.checked_sub(cnst) else {
                ok = false;
                break;
            };
            raw_terms.push((col, coeff));
            upper = next_u;
        }
        if ok && let Some(deriv) = exact::Derivation::raw_exact(raw_terms, upper) {
            let proof = if all_rows.is_empty() && all_cols.is_empty() {
                pf::CutProof::uncertified(val)
            } else {
                let base_ev = pf::ProofEvidence::Combined(pf::CombinedProof::new(
                    all_rows,
                    all_cols,
                    1,
                    pf::RoundMode::Exact,
                ));
                pf::CutProof::relaxed(
                    val,
                    pf::RelaxedProof::new(
                        Box::new(base_ev),
                        1,
                        Vec::new(),
                        Vec::new(),
                        pf::RoundMode::Exact,
                    ),
                )
            };
            if let Some(cut_obj) = separate::finalize_cut_with_fallback(
                &deriv,
                cut::SeparatorSlot::Implied,
                env,
                &[],
                proof,
            ) && cut_obj.dynamism().is_some_and(|d| d <= super::MAX_DYNAMISM)
            {
                let viol = cut_obj.activity(env.relaxation.point) - (cut_obj.upper() as f64);
                let eff = cut_obj.efficacy(env.relaxation.point);
                if viol.is_finite() && viol >= ctx.min_viol && eff.is_finite() && eff >= ctx.min_eff
                {
                    ctx.cuts.push(cut_obj);
                    return;
                }
            }
        }
    }

    matched.sort_by(|l, r| {
        let score = |lit: structure::BinaryLiteral, cap: i128| {
            (cap as f64) * separate::literal_value(lit, env.relaxation.point)
        };
        score(r.0, r.2)
            .total_cmp(&score(l.0, l.2))
            .then_with(|| l.0.cmp(&r.0))
    });
    let Some((lit_a, rel_a, cap_a)) = matched.first().copied() else {
        return;
    };
    for &(lit_b, rel_b, cap_b) in matched.iter().skip(1) {
        if *ctx.work >= env.control.budget || env.is_cancelled() {
            break;
        }
        *ctx.work = ctx.work.saturating_add(1);
        emit_upper_pair_split_cut(
            env,
            target,
            glob_hi,
            (lit_a, rel_a, cap_a),
            (lit_b, rel_b, cap_b),
            ctx,
        );
    }
}

fn emit_upper_pair_split_cut(
    env: &separate::SeparationEnv<'_>,
    target: &CliqueAnchorTarget<'_>,
    glob_hi: i64,
    (lit_a, rel_a, cap_a): (
        structure::BinaryLiteral,
        &super::relations::VarBoundRelation,
        i128,
    ),
    (lit_b, rel_b, cap_b): (
        structure::BinaryLiteral,
        &super::relations::VarBoundRelation,
        i128,
    ),
    ctx: &mut super::CliqueImpliedCtx<'_>,
) {
    let Some(val) = separate::join_validity(target.base_val, rel_a.validity, env.scope.lineage)
        .and_then(|v| separate::join_validity(v, rel_b.validity, env.scope.lineage))
    else {
        return;
    };
    if env.is_certified_vipr()
        && (!vub_rows_exact_linear(env, target.target_col, rel_a, val)
            || !vub_rows_exact_linear(env, target.target_col, rel_b, val)
            || !clique_rows_exact_linear(env, &target.rec.members, target.clique_rows, val))
    {
        return;
    }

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
    let Some(deriv) = exact::Derivation::raw_exact(raw_terms, upper) else {
        return;
    };

    // Disjunction splits on `lit_a.column`: `x <= 0` on arm 0, `x >= 1` on arm 1.
    let (prems_lit_zero, prems_lit_one) = {
        let mut p_zero = Vec::new();
        for &(rp, w) in &rel_b.rows {
            p_zero.push((pf::SplitPremise::Row(rp), w));
        }
        p_zero.extend(
            rel_b
                .cols
                .iter()
                .map(|&(cp, w)| (pf::SplitPremise::Column(cp), w)),
        );
        p_zero.push((pf::SplitPremise::Assumed, cap_a));

        let mut p_one = Vec::new();
        for &(rp, w) in &rel_a.rows {
            p_one.push((pf::SplitPremise::Row(rp), w));
        }
        p_one.extend(
            rel_a
                .cols
                .iter()
                .map(|&(cp, w)| (pf::SplitPremise::Column(cp), w)),
        );
        for &(rp, w) in target.clique_rows {
            let Some(scaled) = cap_b.checked_mul(w) else {
                return;
            };
            p_one.push((pf::SplitPremise::Row(rp), scaled));
        }
        push_clique_other_member_bounds(&target.rec.members, lit_a, lit_b, cap_b, &mut p_one);
        p_one.push((pf::SplitPremise::Assumed, cap_b));

        (p_zero, p_one)
    };
    let arms = match lit_a.polarity {
        structure::BinaryPolarity::One => [
            pf::SplitArm::new(1, prems_lit_zero),
            pf::SplitArm::new(1, prems_lit_one),
        ],
        structure::BinaryPolarity::Zero => [
            pf::SplitArm::new(1, prems_lit_one),
            pf::SplitArm::new(1, prems_lit_zero),
        ],
    };
    let proof = pf::CutProof::split(val, pf::SplitProof::new(vec![(lit_a.column, 1)], 0, arms));
    if let Some(cut) =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Implied, env, &[], proof)
        && cut.dynamism().is_some_and(|d| d <= super::MAX_DYNAMISM)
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
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_model::kernel::{cut_proof as pf, structure};

    use crate::env as separate;
    use crate::exact;
    use crate::families::implied;
    use crate::families::implied::relations;

    #[test]
    fn upper_pair_split_cut_includes_relation_column_premises() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let x = b.add_continuous(0, 10).expect("x");
        let y0 = b.add_binary().expect("y0");
        let y1 = b.add_binary().expect("y1");
        let rc = b
            .add_linear_domain(vec![(y0, 1), (y1, 1)], domain::Range::AtMost(1), tag(0))
            .expect("rc");
        let r0 = b
            .add_linear_domain(vec![(x, 1), (y0, 6)], domain::Range::AtMost(10), tag(1))
            .expect("r0");
        let r1 = b
            .add_linear_domain(vec![(x, 1), (y1, 6)], domain::Range::AtMost(10), tag(2))
            .expect("r1");
        b.add_level(
            objective::Sense::Maximize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [6.0_f64, 0.5_f64, 0.5_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let lit_a = structure::BinaryLiteral::new(y0, structure::BinaryPolarity::One);
        let lit_b = structure::BinaryLiteral::new(y1, structure::BinaryPolarity::One);
        let rec = structure::CliqueRecord {
            members: vec![lit_a, lit_b],
            sense: structure::CliqueSense::AtMostOne,
            support: Some(rc),
            validity: prob.validity(),
        };
        let col_prem_a = pf::ColumnPremise::new(x, domain::Side::Upper, 10);
        let col_prem_b = pf::ColumnPremise::new(y1, domain::Side::Lower, 0);
        let rel_a = relations::VarBoundRelation {
            lit: lit_a.negated(),
            lo_off: 4,
            hi_off: 10,
            rows: vec![(pf::RowPremise::problem(r0, domain::Side::Upper, 1, 10), 1)],
            cols: vec![(col_prem_a, 1)],
            validity: prob.validity(),
        };
        let rel_b = relations::VarBoundRelation {
            lit: lit_b.negated(),
            lo_off: 4,
            hi_off: 10,
            rows: vec![(pf::RowPremise::problem(r1, domain::Side::Upper, 1, 10), 1)],
            cols: vec![(col_prem_b, 1)],
            validity: prob.validity(),
        };
        let clique_rows = [(pf::RowPremise::problem(rc, domain::Side::Upper, 1, 1), 1)];
        let target = super::CliqueAnchorTarget {
            rec: &rec,
            clique_rows: &clique_rows,
            base_val: prob.validity(),
            target_col: x,
        };
        let mut cuts = Vec::new();
        let mut work = 0_u64;
        let lookup = separate::SupportBaseLookup::new(prob.constraints().len(), &[]);
        let vubs = relations::RelationMap::new();
        let mut ctx = implied::CliqueImpliedCtx {
            lookup: &lookup,
            vubs: &vubs,
            cuts: &mut cuts,
            min_viol: 0.0,
            min_eff: 0.0,
            work: &mut work,
        };
        super::emit_upper_pair_split_cut(
            &env,
            &target,
            10,
            (lit_a, &rel_a, 6),
            (lit_b, &rel_b, 6),
            &mut ctx,
        );
        assert_eq!(cuts.len(), 1);
        let cut = cuts.first().expect("one cut");
        let pf::ProofEvidence::Split(split) = &cut.proof().evidence else {
            panic!("expected split proof");
        };
        let [arm_zero, arm_one] = &split.arms;
        assert!(
            arm_zero
                .premises
                .contains(&(pf::SplitPremise::Column(col_prem_b), 1))
        );
        assert!(
            arm_one
                .premises
                .contains(&(pf::SplitPremise::Column(col_prem_a), 1))
        );
    }
}
