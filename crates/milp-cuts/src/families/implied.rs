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

use milp_core::domain;
use milp_core::problem::column;
use milp_model::kernel::{cut, cut_proof, structure};

use crate::env as separate;
use crate::exact;

const MIN_VIOL: f64 = 1e-5;
const MAX_DYNAMISM: u128 = 1_000_000;

/// Separates implied variable-bound and clique-aggregated variable-bound cuts.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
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
    let has_support = env
        .model
        .structure
        .implications
        .edges()
        .iter()
        .any(|e| e.support.is_some())
        || env
            .model
            .structure
            .cliques
            .records()
            .iter()
            .any(|r| r.support.is_some());
    let lookup = if has_support {
        separate::SupportBaseLookup::new(env.model.problem.constraints().len(), bases)
    } else {
        separate::SupportBaseLookup::new(0, separate::BaseSlices::default())
    };
    let build_budget = (env.control.budget / 2).max(1);

    let (vubs_by_var, vlbs_by_var) =
        relations::collect_relations(env, bases, &lookup, build_budget, &mut work);
    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(cuts, work);
    }

    // 1. Direct strengthened implied variable bounds from binary implications & 2-var rows.
    let mut non_viol_seen = 0_usize;
    for (side, relations) in [
        (domain::Side::Upper, &vubs_by_var),
        (domain::Side::Lower, &vlbs_by_var),
    ] {
        for (&col, rels) in relations {
            if env.is_cancelled() {
                return separate::SeparationResult::cancelled(cuts, work);
            }
            if work >= env.control.budget {
                break;
            }
            for rel in rels {
                if !is_direct_bound_violated(env, (col, side), rel, min_viol) {
                    non_viol_seen = non_viol_seen.saturating_add(1);
                    if non_viol_seen.is_multiple_of(4) {
                        work = work.saturating_add(1);
                    }
                    continue;
                }
                work = work.saturating_add(2);
                cuts.extend(direct_bound_cut(env, (col, side), rel, min_eff));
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
        gub_form::emit_gub_link_cuts(env, min_viol, min_eff, &mut work, &mut cuts);
    }

    separate::SeparationResult::completed(cuts, work)
}

/// Sign turning a bound on `side` into its `<=` form: `s * x - s * (hi - lo) * lit <= s * lo`.
fn side_sign(side: domain::Side) -> i128 {
    match side {
        domain::Side::Upper => 1,
        domain::Side::Lower => -1,
    }
}

fn is_direct_bound_violated(
    env: &separate::SeparationEnv<'_>,
    (col, side): (column::Id, domain::Side),
    rel: &relations::VarBoundRelation,
    min_viol: f64,
) -> bool {
    let Some(jump) = rel.hi_off.checked_sub(rel.lo_off) else {
        return false;
    };
    let sign = side_sign(side) as f64;
    let y_val = separate::literal_value(rel.lit, env.relaxation.point);
    let lhs_val = sign * env.relaxation.value(col) - sign * (jump as f64) * y_val;

    lhs_val.is_finite() && lhs_val > sign * (rel.lo_off as f64) + min_viol
}

fn direct_bound_cut(
    env: &separate::SeparationEnv<'_>,
    (col, side): (column::Id, domain::Side),
    rel: &relations::VarBoundRelation,
    min_eff: f64,
) -> Option<cut::Cut> {
    let sign = side_sign(side);
    let jump = rel.hi_off.checked_sub(rel.lo_off)?;
    let validity = separate::join_validity(rel.validity, env.scope.validity, env.scope.lineage)?;
    let (bin_term, bin_cnst) = separate::literal_restore(rel.lit, jump.checked_mul(-sign)?)?;
    let upper = rel.lo_off.checked_mul(sign)?.checked_sub(bin_cnst)?;
    let deriv = exact::Derivation::raw_exact(vec![(col, sign), bin_term], upper)?;

    // The caller has already checked the violation.
    finalize_cut(
        env,
        &deriv,
        rel.to_cut_proof(env.scope.guard(validity)),
        f64::NEG_INFINITY,
        min_eff,
    )
}

/// Finalizes `deriv`, keeping the cut only within [`MAX_DYNAMISM`] and at or above both floors.
fn finalize_cut(
    env: &separate::SeparationEnv<'_>,
    deriv: &exact::Derivation,
    proof: cut_proof::CutProof,
    min_viol: f64,
    min_eff: f64,
) -> Option<cut::Cut> {
    let slot = cut::SeparatorSlot::Implied;
    let cut = separate::finalize_cut_with_fallback(
        deriv,
        slot,
        env,
        separate::BaseSlices::default(),
        proof,
    )?;
    let viol = cut.activity(env.relaxation.point) - (cut.upper() as f64);
    let is_kept = cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM)
        && viol.is_finite()
        && viol >= min_viol
        && env.relaxation.is_separated_by(&cut, min_eff);

    is_kept.then_some(cut)
}

struct CliqueImpliedCtx<'a> {
    lookup: &'a separate::SupportBaseLookup<'a>,
    vubs: &'a relations::RelationMap,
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
    let mut cols_by_lit: BTreeMap<structure::BinaryLiteral, Vec<column::Id>> = BTreeMap::new();
    let mut vubs_by_col_lit: BTreeMap<
        column::Id,
        BTreeMap<structure::BinaryLiteral, &relations::VarBoundRelation>,
    > = BTreeMap::new();
    for (&target_col, rels) in ctx.vubs {
        let mut by_lit: BTreeMap<structure::BinaryLiteral, &relations::VarBoundRelation> =
            BTreeMap::new();
        for rel in rels {
            by_lit.entry(rel.lit).or_insert(rel);
        }
        if by_lit.len() < 2 {
            continue;
        }
        for &lit in by_lit.keys() {
            cols_by_lit.entry(lit).or_default().push(target_col);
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
        for lit in rec.members.iter().flat_map(|&m| [m, m.negated()]) {
            for &target_col in cols_by_lit.get(&lit).into_iter().flatten() {
                let count = hit_counts.entry(target_col).or_insert(0);
                *count = count.saturating_add(1);
            }
        }
        for (target_col, hits) in hit_counts {
            if hits < 2 {
                continue;
            }
            if *ctx.work >= env.control.budget || env.is_cancelled() {
                break;
            }
            *ctx.work = ctx.work.saturating_add(4);
            let Some(by_lit) = vubs_by_col_lit.get(&target_col) else {
                continue;
            };
            let Some(sides) = env.relaxation.col_sides.get(target_col.slot()) else {
                continue;
            };
            let target = clique_vub::CliqueAnchorTarget {
                rec,
                clique_rows: &clique_rows,
                base_val,
                target_col,
            };
            if let Some(glob_lo) = sides.exact_lower() {
                clique_vub::emit_lower_anchored_clique_vub(env, &target, glob_lo, by_lit, ctx);
            }
            if let Some(glob_hi) = sides.exact_upper() {
                clique_vub::emit_upper_anchored_clique_vub(env, &target, glob_hi, by_lit, ctx);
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
    use crate::settings;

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
        let lookup = separate::SupportBaseLookup::new(
            prob.constraints().len(),
            separate::BaseSlices::new(&bases),
        );
        let mut work_struct = 0_u64;
        let (vubs_struct, _) = implied::relations::collect_relations(
            &env_struct,
            separate::BaseSlices::default(),
            &lookup,
            1_000,
            &mut work_struct,
        );
        assert_eq!(vubs_struct.get(&cont).map(Vec::len), Some(1));

        let empty_st = structure::Structure::new();
        let derived = crate::vub::DerivedVubIndex::from_bases(
            &prob,
            &col_sides,
            prob.validity(),
            None,
            separate::BaseSlices::new(&bases),
        );
        let env_derived = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &empty_st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived);
        let mut work_derived = 0_u64;
        let (vubs_derived, _) = implied::relations::collect_relations(
            &env_derived,
            separate::BaseSlices::default(),
            &lookup,
            1_000,
            &mut work_derived,
        );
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
        let res_std = implied::separate(&env_std, separate::BaseSlices::default());
        assert_eq!(res_std.cuts.len(), 1);
        assert_eq!(res_std.cuts.first().expect("one cut").upper(), 10);

        let env_vipr = env_std.with_certified(policy::CertifiedMode::Vipr);
        let res_vipr = implied::separate(&env_vipr, separate::BaseSlices::default());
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
        let res = implied::separate(&env, separate::BaseSlices::new(&bases));
        assert!(
            res.cuts
                .iter()
                .any(|c| c.efficacy(&point) > 1e-4 && c.terms().len() == 3),
            "expected clique-aggregated implied cut even when 2-var implications are individually satisfied: {:?}",
            res.cuts
        );
    }

    #[test]
    fn clique_targets_stop_on_a_spent_budget() {
        let mut b = builder::Builder::new();
        let ys = [(); 3].map(|()| b.add_binary().expect("binary"));
        let targets = [(); 2].map(|()| b.add_continuous(0, 100).expect("target"));
        let origin = constraint::Origin::Model(constraint::Tag::new(0));
        let packing = b
            .add_linear_domain(
                ys.map(|y| (y, 1)).to_vec(),
                domain::Range::AtMost(1),
                origin,
            )
            .expect("packing");
        b.objective(targets.map(|x| (x, 1)).to_vec())
            .expect("objective");
        let prob = b.build().expect("problem");
        let ones = ys.map(|y| structure::BinaryLiteral::new(y, structure::BinaryPolarity::One));
        let mut st = structure::Structure::new();
        st.cliques.insert(structure::CliqueRecord {
            members: ones.to_vec(),
            sense: structure::CliqueSense::AtMostOne,
            support: Some(packing),
            validity: prob.validity(),
        });
        // `y0 = 1` and `y1 = 1` each cap both targets.
        let [y0, y1, _] = ones;
        let caps = [(y0, 10), (y1, 20)].map(|(lit, cap)| implied::relations::VarBoundRelation {
            lit: lit.negated(),
            lo_off: cap,
            hi_off: 100,
            rows: Vec::new(),
            cols: Vec::new(),
            validity: prob.validity(),
        });
        let vubs = targets.map(|x| (x, caps.to_vec())).into_iter().collect();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let lookup = separate::SupportBaseLookup::new(
            prob.constraints().len(),
            separate::BaseSlices::new(&bases),
        );
        let point = [0.4, 0.4, 0.2, 40.0, 40.0];
        let run = |budget| {
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_control(separate::PassControl::new(
                settings::CutSettings::default(),
                budget,
                None,
            ));
            let (mut work, mut cuts) = (0_u64, Vec::new());
            let mut ctx = implied::CliqueImpliedCtx {
                lookup: &lookup,
                vubs: &vubs,
                min_viol: 0.0,
                min_eff: 0.0,
                work: &mut work,
                cuts: &mut cuts,
            };
            implied::separate_clique_implied(&env, &mut ctx);
            (work, cuts.len())
        };
        // One unit for the clique, then four per target plus one for its pair.
        assert_eq!(run(1), (1, 0));
        assert_eq!(run(2), (5, 0));
        assert_eq!(run(6), (6, 1));
        assert_eq!(run(1_000), (11, 2));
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
        let res = implied::separate(&env, separate::BaseSlices::default());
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
        let res = implied::separate(&env, separate::BaseSlices::new(&bases));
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
        let res = implied::separate(&env, separate::BaseSlices::new(&bases));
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
        let res = implied::separate(&env, separate::BaseSlices::new(&bases));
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
        let res = implied::separate(&env, separate::BaseSlices::default());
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
