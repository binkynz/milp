//! Lower- and upper-anchored clique variable-bound cut emission with exact split proofs.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::{cut, cut_proof as pf, structure};

use super::relations::VarBoundRelation;
use crate::env as separate;
use crate::exact;

/// Clique literal, the variable bound anchored at it, and the capacity between its two bounds.
type AnchoredLiteral<'a> = (structure::BinaryLiteral, &'a VarBoundRelation, i128);

pub(super) struct CliqueAnchorTarget<'a> {
    pub(super) rec: &'a structure::CliqueRecord,
    pub(super) clique_rows: &'a [(pf::RowPremise, i128)],
    pub(super) base_val: validity::Validity,
    pub(super) target_col: column::Id,
}

fn vub_rows_exact_linear(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    rel: &VarBoundRelation,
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
    let Some((terms, upper)) = separate::clique_row(members) else {
        return false;
    };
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

/// Two clique literals `a` and `b` whose variable bounds share one anchor, with the capacity each
/// adds to it.
struct AnchoredPair<'a> {
    rel_a: &'a VarBoundRelation,
    rel_b: &'a VarBoundRelation,
    lit_a: structure::BinaryLiteral,
    lit_b: structure::BinaryLiteral,
    cap_a: i128,
    cap_b: i128,
}

impl AnchoredPair<'_> {
    /// Proves the pair's cut by splitting on `lit_a.column`: `x <= 0` on arm 0, `x >= 1` on arm 1.
    ///
    /// `off_a` is the variable bound that applies while `lit_a` is off and `on_a` the one that
    /// applies while it is on, when the clique forces `lit_b` off.
    fn split_proof(
        &self,
        env: &separate::SeparationEnv<'_>,
        target: &CliqueAnchorTarget<'_>,
        off_a: &VarBoundRelation,
        on_a: &VarBoundRelation,
    ) -> Option<pf::CutProof> {
        let lineage = env.scope.lineage;
        let val = separate::join_validity(target.base_val, self.rel_a.validity, lineage)
            .and_then(|v| separate::join_validity(v, self.rel_b.validity, lineage))?;
        if env.is_certified_vipr()
            && (!vub_rows_exact_linear(env, target.target_col, self.rel_a, val)
                || !vub_rows_exact_linear(env, target.target_col, self.rel_b, val)
                || !clique_rows_exact_linear(env, &target.rec.members, target.clique_rows, val))
        {
            return None;
        }

        let mut lit_off = split_premises(off_a);
        lit_off.push((pf::SplitPremise::Assumed, self.cap_a));
        let mut lit_on = split_premises(on_a);
        for &(rp, w) in target.clique_rows {
            lit_on.push((pf::SplitPremise::Row(rp), self.cap_b.checked_mul(w)?));
        }
        push_clique_other_member_bounds(
            &target.rec.members,
            self.lit_a,
            self.lit_b,
            self.cap_b,
            &mut lit_on,
        );
        lit_on.push((pf::SplitPremise::Assumed, self.cap_b));
        let arms = match self.lit_a.polarity {
            structure::BinaryPolarity::One => [lit_off, lit_on],
            structure::BinaryPolarity::Zero => [lit_on, lit_off],
        };

        Some(pf::CutProof::split(
            env.scope.guard(val),
            pf::SplitProof::new(
                vec![(self.lit_a.column, 1)],
                0,
                arms.map(|premises| pf::SplitArm::new(1, premises)),
            ),
        ))
    }
}

fn split_premises(rel: &VarBoundRelation) -> Vec<(pf::SplitPremise, i128)> {
    let rows = rel
        .rows
        .iter()
        .map(|&(rp, w)| (pf::SplitPremise::Row(rp), w));
    let cols = rel
        .cols
        .iter()
        .map(|&(cp, w)| (pf::SplitPremise::Column(cp), w));

    rows.chain(cols).collect()
}

pub(super) fn emit_lower_anchored_clique_vub(
    env: &separate::SeparationEnv<'_>,
    target: &CliqueAnchorTarget<'_>,
    glob_lo: i64,
    by_lit: &BTreeMap<structure::BinaryLiteral, &VarBoundRelation>,
    ctx: &mut super::CliqueImpliedCtx<'_>,
) {
    let anchor = i128::from(glob_lo);
    let mut matched = target
        .rec
        .members
        .iter()
        .filter_map(|m| by_lit.get(m).copied())
        .filter(|rel| rel.lo_off == anchor);
    let (Some(rel_a), Some(rel_b)) = (matched.next(), matched.next()) else {
        return;
    };
    let Some(proof) = lower_anchor_proof(env, target, anchor, rel_a, rel_b) else {
        return;
    };
    let Some(deriv) = exact::Derivation::raw_exact(vec![(target.target_col, 1)], anchor) else {
        return;
    };
    ctx.cuts.extend(super::finalize_cut(
        env,
        &deriv,
        proof,
        ctx.min_viol,
        ctx.min_eff,
    ));
}

/// Proves that the target never exceeds `anchor`, since at most one of two clique literals is on.
fn lower_anchor_proof(
    env: &separate::SeparationEnv<'_>,
    target: &CliqueAnchorTarget<'_>,
    anchor: i128,
    rel_a: &VarBoundRelation,
    rel_b: &VarBoundRelation,
) -> Option<pf::CutProof> {
    let cap_a = rel_a.hi_off.checked_sub(anchor)?;
    let cap_b = rel_b.hi_off.checked_sub(anchor)?;
    if cap_a == 0 || cap_b == 0 {
        let rel = if cap_a == 0 { rel_a } else { rel_b };
        let val = separate::join_validity(target.base_val, rel.validity, env.scope.lineage)?;
        return Some(rel.to_cut_proof(env.scope.guard(val)));
    }
    if cap_a < 0 || cap_b < 0 {
        return None;
    }
    let pair = AnchoredPair {
        rel_a,
        rel_b,
        lit_a: rel_a.lit,
        lit_b: rel_b.lit,
        cap_a,
        cap_b,
    };

    pair.split_proof(env, target, rel_a, rel_b)
}

pub(super) fn emit_upper_anchored_clique_vub(
    env: &separate::SeparationEnv<'_>,
    target: &CliqueAnchorTarget<'_>,
    glob_hi: i64,
    by_lit: &BTreeMap<structure::BinaryLiteral, &VarBoundRelation>,
    ctx: &mut super::CliqueImpliedCtx<'_>,
) {
    let mut matched: Vec<AnchoredLiteral<'_>> = Vec::new();
    for &m in &target.rec.members {
        if let Some(&rel) = by_lit.get(&m.negated())
            && rel.hi_off == i128::from(glob_hi)
            && rel.hi_off > rel.lo_off
            && let Some(cap) = rel.hi_off.checked_sub(rel.lo_off)
        {
            matched.push((m, rel, cap));
        }
    }
    if matched.len() < 2 {
        return;
    }
    if matched.len() >= 3
        && !env.is_certified_vipr()
        && let Some(cut) = aggregated_upper_cut(env, target, glob_hi, &matched, ctx)
    {
        ctx.cuts.push(cut);
        return;
    }

    matched.sort_by(|l, r| {
        let score = |lit: structure::BinaryLiteral, cap: i128| {
            (cap as f64) * separate::literal_value(lit, env.relaxation.point)
        };
        score(r.0, r.2)
            .total_cmp(&score(l.0, l.2))
            .then_with(|| l.0.cmp(&r.0))
    });
    let Some((&first, rest)) = matched.split_first() else {
        return;
    };
    for &other in rest {
        if env.must_stop(*ctx.work) {
            break;
        }
        *ctx.work = ctx.work.saturating_add(1);
        emit_upper_pair_split_cut(env, target, glob_hi, first, other, ctx);
    }
}

/// Builds the cut over every matched literal at once, which no single split proves.
fn aggregated_upper_cut(
    env: &separate::SeparationEnv<'_>,
    target: &CliqueAnchorTarget<'_>,
    glob_hi: i64,
    matched: &[AnchoredLiteral<'_>],
    ctx: &super::CliqueImpliedCtx<'_>,
) -> Option<cut::Cut> {
    let mut validity = target.base_val;
    let mut rows = target.clique_rows.to_vec();
    let mut cols = Vec::new();
    for (_, rel, _) in matched {
        validity = separate::join_validity(validity, rel.validity, env.scope.lineage)?;
        rows.extend(rel.rows.iter().copied());
        cols.extend(rel.cols.iter().copied());
    }
    let literals = matched.iter().map(|&(lit, _, cap)| (lit, cap));
    let deriv = upper_anchor_row(target.target_col, glob_hi, literals)?;
    let guard = env.scope.guard(validity);
    let proof = if rows.is_empty() && cols.is_empty() {
        pf::CutProof::uncertified(guard)
    } else {
        let combined = pf::CombinedProof::new(rows, cols, 1, pf::RoundMode::Exact);
        pf::CutProof::relaxed(
            guard,
            pf::RelaxedProof::new(
                Box::new(pf::ProofEvidence::Combined(combined)),
                1,
                Vec::new(),
                Vec::new(),
                pf::RoundMode::Exact,
            ),
        )
    };

    super::finalize_cut(env, &deriv, proof, ctx.min_viol, ctx.min_eff)
}

fn emit_upper_pair_split_cut(
    env: &separate::SeparationEnv<'_>,
    target: &CliqueAnchorTarget<'_>,
    glob_hi: i64,
    (lit_a, rel_a, cap_a): AnchoredLiteral<'_>,
    (lit_b, rel_b, cap_b): AnchoredLiteral<'_>,
    ctx: &mut super::CliqueImpliedCtx<'_>,
) {
    let pair = AnchoredPair {
        rel_a,
        rel_b,
        lit_a,
        lit_b,
        cap_a,
        cap_b,
    };
    let Some(proof) = pair.split_proof(env, target, rel_b, rel_a) else {
        return;
    };
    let Some(deriv) =
        upper_anchor_row(target.target_col, glob_hi, [(lit_a, cap_a), (lit_b, cap_b)])
    else {
        return;
    };
    ctx.cuts.extend(super::finalize_cut(
        env,
        &deriv,
        proof,
        ctx.min_viol,
        ctx.min_eff,
    ));
}

/// Builds `target + sum cap * lit <= glob_hi`.
fn upper_anchor_row(
    target: column::Id,
    glob_hi: i64,
    literals: impl IntoIterator<Item = (structure::BinaryLiteral, i128)>,
) -> Option<exact::Derivation> {
    let mut terms: Vec<(column::Id, i128)> = vec![(target, 1)];
    let mut upper = i128::from(glob_hi);
    for (lit, cap) in literals {
        let (term, constant) = separate::literal_restore(lit, cap)?;
        terms.push(term);
        upper = upper.checked_sub(constant)?;
    }

    exact::Derivation::raw_exact(terms, upper)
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
        let lookup = separate::SupportBaseLookup::new(
            prob.constraints().len(),
            separate::BaseSlices::default(),
        );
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
