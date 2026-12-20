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

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_core::space::validity;
use milp_exact::integer;
use milp_model::kernel::{cut, cut_proof as pf, structure};

use self::clique_vub::{
    CliqueAnchorTarget, emit_lower_anchored_clique_vub, emit_upper_anchored_clique_vub,
};
use crate::env as separate;
use crate::exact;

const MIN_VIOL: f64 = 1e-5;
const MAX_DYNAMISM: u128 = 1_000_000;

#[derive(Clone)]
struct VarBoundRelation {
    lit: structure::BinaryLiteral,
    lo_off: i128,
    hi_off: i128,
    rows: Vec<(pf::RowPremise, i128)>,
    cols: Vec<(pf::ColumnPremise, i128)>,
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

    // 1. Scan structure implications first so `vubs_by_var` / `vlbs_by_var` are populated for
    //    both direct 2-var implied cuts (checked on emission) and clique-implied aggregation.
    for (idx, edge) in env.model.structure.implications.edges().iter().enumerate() {
        if env.is_cancelled() || *work >= build_budget {
            return (vubs, vlbs);
        }
        if idx.is_multiple_of(4) {
            *work = work.saturating_add(1);
        }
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
        let Some((trig_col, trig_is_one)) = separate::edge_implied_binary_trigger(edge) else {
            continue;
        };
        let pol = if trig_is_one {
            structure::BinaryPolarity::One
        } else {
            structure::BinaryPolarity::Zero
        };
        let lit = structure::BinaryLiteral::new(trig_col, pol);
        let Some(sides) = env.relaxation.col_sides.get(edge.implied.column.slot()) else {
            continue;
        };

        match edge.implied.side {
            domain::Side::Upper => {
                let Some(hi) = sides.exact_upper() else {
                    continue;
                };
                if edge.implied.value >= hi {
                    continue;
                }
                let neg_lit = lit.negated();
                *work = work.saturating_add(1);
                let (rows, val) = if let Some(support_id) = edge.support
                    && let Some((rows, row_val)) =
                        lookup.row_premises_from_support(env, support_id, &[lit])
                    && !rows.is_empty()
                {
                    let Some(val) =
                        separate::join_validity(edge.validity, row_val, env.scope.lineage)
                    else {
                        continue;
                    };
                    (rows, val)
                } else if !env.is_certified_vipr() {
                    (Vec::new(), edge.validity)
                } else {
                    continue;
                };
                let cols = vec![(
                    pf::ColumnPremise::new(edge.implied.column, domain::Side::Upper, hi),
                    1,
                )];
                insert_vub_relation(
                    &mut vubs,
                    env,
                    edge.implied.column,
                    VarBoundRelation {
                        lit: neg_lit,
                        lo_off: i128::from(edge.implied.value),
                        hi_off: i128::from(hi),
                        rows,
                        cols,
                        validity: val,
                    },
                );
            }
            domain::Side::Lower => {
                let Some(lo) = sides.exact_lower() else {
                    continue;
                };
                if edge.implied.value <= lo {
                    continue;
                }
                *work = work.saturating_add(1);
                let (rows, val) = if let Some(support_id) = edge.support
                    && let Some((rows, row_val)) =
                        lookup.row_premises_from_support(env, support_id, &[lit])
                    && !rows.is_empty()
                {
                    let Some(val) =
                        separate::join_validity(edge.validity, row_val, env.scope.lineage)
                    else {
                        continue;
                    };
                    (rows, val)
                } else if !env.is_certified_vipr() {
                    (Vec::new(), edge.validity)
                } else {
                    continue;
                };
                let cols = vec![(
                    pf::ColumnPremise::new(edge.implied.column, domain::Side::Lower, lo),
                    1,
                )];
                insert_vlb_relation(
                    &mut vlbs,
                    env,
                    edge.implied.column,
                    VarBoundRelation {
                        lit,
                        lo_off: i128::from(lo),
                        hi_off: i128::from(edge.implied.value),
                        rows,
                        cols,
                        validity: val,
                    },
                );
            }
        }
    }

    let mut local_derived: Option<crate::vub::DerivedVubIndex> = None;
    if env.vlbs().is_none() {
        let Some(mut built) = crate::vub::DerivedVubIndex::from_bases_budgeted(
            env.model.problem,
            env.relaxation.col_sides,
            env.scope,
            bases,
            crate::vub::DerivedWorkMeter::new(build_budget, work, env.control.cancel),
        ) else {
            return (vubs, vlbs);
        };
        if built
            .merge_vub_table_budgeted(
                env.model.problem,
                &env.model.structure.vubs,
                build_budget,
                work,
                env.control.cancel,
            )
            .is_none()
        {
            return (vubs, vlbs);
        }
        local_derived = Some(built);
    }
    let eff_env = match local_derived.as_ref() {
        Some(idx) => env.with_derived_vubs(idx),
        None => *env,
    };
    let env = &eff_env;

    // 2. Registered static and derived VUB entries via `DerivedVubIndex`.
    for vub in crate::vub::iter_all_vubs(env.model.problem, env.vubs()) {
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
        let (rows, row_val) = match env.derived_vub_premise(*vub) {
            Some((rows, row_val)) => (rows, row_val),
            None if !env.is_certified_vipr() => (Vec::new(), vub.validity),
            None => continue,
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
            insert_vub_relation(
                &mut vubs,
                env,
                vub.variable,
                VarBoundRelation {
                    lit,
                    lo_off,
                    hi_off,
                    rows,
                    cols,
                    validity: val,
                },
            );
        }
    }

    // 3. Read pre-indexed derived VLBs directly from `DerivedVubIndex`.
    if let Some(vlb_table) = env.vlbs() {
        for vlb in crate::vub::iter_all_vubs(env.model.problem, vlb_table) {
            if env.is_cancelled() || *work >= build_budget {
                return (vubs, vlbs);
            }
            *work = work.saturating_add(1);
            if vlb.variable == vlb.binary || vlb.factor == 0 {
                continue;
            }
            if !structure::is_valid_at(vlb.validity, env.scope.level, env.scope.lineage)
                || !separate::is_binary_column(
                    env.model.problem,
                    env.relaxation.col_sides,
                    vlb.binary,
                )
            {
                continue;
            }
            let (rows, row_val) = match env.derived_vlb_premise(*vlb) {
                Some((rows, row_val)) => (rows, row_val),
                None if !env.is_certified_vipr() => (Vec::new(), vlb.validity),
                None => continue,
            };
            let Some(val) = separate::join_validity(vlb.validity, row_val, env.scope.lineage)
            else {
                continue;
            };
            let mut cols = Vec::new();
            separate::push_local_binary_premises(
                env.model.problem,
                vlb.binary,
                vlb.factor < 0,
                vlb.factor.abs(),
                &mut cols,
            );
            let (lit, lo_off, hi_off) = if vlb.factor > 0 {
                (
                    structure::BinaryLiteral::new(vlb.binary, structure::BinaryPolarity::One),
                    vlb.offset,
                    vlb.offset.saturating_add(vlb.factor),
                )
            } else {
                (
                    structure::BinaryLiteral::new(vlb.binary, structure::BinaryPolarity::Zero),
                    vlb.offset.saturating_add(vlb.factor),
                    vlb.offset,
                )
            };
            if hi_off > lo_off {
                insert_vlb_relation(
                    &mut vlbs,
                    env,
                    vlb.variable,
                    VarBoundRelation {
                        lit,
                        lo_off,
                        hi_off,
                        rows,
                        cols,
                        validity: val,
                    },
                );
            }
        }
    }

    (vubs, vlbs)
}

fn insert_vub_relation(
    vubs: &mut RelationMap,
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    rel: VarBoundRelation,
) {
    let list = vubs.entry(col).or_default();
    let Some(prev) = list.iter_mut().find(|existing| existing.lit == rel.lit) else {
        list.push(rel);
        return;
    };
    let replace = if rel.lo_off <= prev.lo_off && rel.hi_off <= prev.hi_off {
        rel.lo_off < prev.lo_off
            || rel.hi_off < prev.hi_off
            || (prev.rows.is_empty() && !rel.rows.is_empty())
    } else if prev.lo_off <= rel.lo_off && prev.hi_off <= rel.hi_off {
        false
    } else {
        let y_val = separate::literal_value(rel.lit, env.relaxation.point);
        let new_rhs =
            (rel.lo_off as f64) + ((rel.hi_off.saturating_sub(rel.lo_off)) as f64) * y_val;
        let prev_rhs =
            (prev.lo_off as f64) + ((prev.hi_off.saturating_sub(prev.lo_off)) as f64) * y_val;
        match new_rhs.total_cmp(&prev_rhs) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => prev.rows.is_empty() && !rel.rows.is_empty(),
        }
    };
    if replace {
        *prev = rel;
    }
}

fn insert_vlb_relation(
    vlbs: &mut RelationMap,
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    rel: VarBoundRelation,
) {
    let list = vlbs.entry(col).or_default();
    let Some(prev) = list.iter_mut().find(|existing| existing.lit == rel.lit) else {
        list.push(rel);
        return;
    };
    let replace = if rel.lo_off >= prev.lo_off && rel.hi_off >= prev.hi_off {
        rel.lo_off > prev.lo_off
            || rel.hi_off > prev.hi_off
            || (prev.rows.is_empty() && !rel.rows.is_empty())
    } else if prev.lo_off >= rel.lo_off && prev.hi_off >= rel.hi_off {
        false
    } else {
        let y_val = separate::literal_value(rel.lit, env.relaxation.point);
        let new_rhs =
            (rel.lo_off as f64) + ((rel.hi_off.saturating_sub(rel.lo_off)) as f64) * y_val;
        let prev_rhs =
            (prev.lo_off as f64) + ((prev.hi_off.saturating_sub(prev.lo_off)) as f64) * y_val;
        match new_rhs.total_cmp(&prev_rhs) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => prev.rows.is_empty() && !rel.rows.is_empty(),
        }
    };
    if replace {
        *prev = rel;
    }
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

#[derive(Clone, Copy)]
struct TargetBoundSpec {
    col: column::Id,
    is_int: bool,
    coeff: i128,
    min_cy: Option<(i128, domain::Side, i64)>,
    max_cy: Option<(i128, domain::Side, i64)>,
}

#[derive(Clone, Copy)]
struct GubFormInput<'a> {
    clique: &'a structure::CliqueRecord,
    spec: TargetBoundSpec,
    upper: i128,
    weights: &'a [i128],
    rows: &'a [(pf::RowPremise, i128)],
    fixed_cols: &'a [(pf::ColumnPremise, i128)],
    validity_scope: validity::Validity,
    min_viol: f64,
    min_eff: f64,
}

fn emit_gub_link_cuts(
    env: &separate::SeparationEnv<'_>,
    min_viol: f64,
    min_eff: f64,
    work: &mut u64,
    found: &mut Vec<cut::Cut>,
) {
    if env.is_certified_vipr() {
        return;
    }

    for link in env.model.structure.gubs.links() {
        if env.is_cancelled() || *work >= env.control.budget {
            break;
        }
        *work = work.saturating_add(1);
        if !structure::is_valid_at(link.validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        let Some(row_id) = link.support else {
            continue;
        };
        let Some(rec) = env.model.structure.cliques.records().get(link.clique_index) else {
            continue;
        };
        if rec.members.len() < 2
            || !structure::is_valid_at(rec.validity, env.scope.level, env.scope.lineage)
        {
            continue;
        }
        let Some(joined) =
            separate::join_validity(env.scope.validity, link.validity, env.scope.lineage)
                .and_then(|v| separate::join_validity(v, rec.validity, env.scope.lineage))
        else {
            continue;
        };
        let Some(target_def) = env.model.problem.columns().get(link.target) else {
            continue;
        };
        let Some(&target_sides) = env.relaxation.col_sides.get(link.target.slot()) else {
            continue;
        };
        let all_bins_valid = rec.members.iter().all(|lit| {
            lit.column != link.target
                && separate::is_binary_column(
                    env.model.problem,
                    env.relaxation.col_sides,
                    lit.column,
                )
        });
        if !all_bins_valid {
            continue;
        }
        let Some(con) = env.model.problem.constraints().get(row_id) else {
            continue;
        };
        let constraint::ConstraintKind::Linear(lin) = con.kind() else {
            continue;
        };
        let Some(row_sides) = env.relaxation.row_sides.get(row_id.slot()) else {
            continue;
        };

        let mut target_coeff_opt = None;
        let mut bin_coeffs: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut fixed_shift = 0_i128;
        let mut fixed_cols: Vec<(pf::ColumnPremise, i128)> = Vec::new();
        let mut row_valid = true;
        for &(col, coeff) in lin.terms() {
            if coeff == 0 {
                continue;
            }
            if col == link.target {
                target_coeff_opt = Some(i128::from(coeff));
                continue;
            }
            if let Some(sides) = env.relaxation.col_sides.get(col.slot())
                && let (Some(lo), Some(hi)) = (sides.exact_lower(), sides.exact_upper())
                && lo == hi
            {
                let Some(prod) = i128::from(coeff).checked_mul(i128::from(lo)) else {
                    row_valid = false;
                    break;
                };
                let Some(next_shift) = fixed_shift.checked_add(prod) else {
                    row_valid = false;
                    break;
                };
                fixed_shift = next_shift;
                fixed_cols.push((
                    pf::ColumnPremise::new(col, domain::Side::Lower, lo),
                    i128::from(coeff).abs(),
                ));
                continue;
            }
            if rec.members.iter().any(|m| m.column == col) {
                bin_coeffs.insert(col, i128::from(coeff));
            } else {
                row_valid = false;
                break;
            }
        }
        let Some(mut a_x) = target_coeff_opt else {
            continue;
        };
        if !row_valid || a_x == 0 {
            continue;
        }

        let mut weights: Vec<i128> = Vec::with_capacity(rec.members.len());
        let mut lit_shift = 0_i128;
        let mut shift_ok = true;
        for &lit in &rec.members {
            let coeff = bin_coeffs.get(&lit.column).copied().unwrap_or(0);
            let (weight, delta_shift) = match lit.polarity {
                structure::BinaryPolarity::One => {
                    let Some(neg) = coeff.checked_neg() else {
                        shift_ok = false;
                        break;
                    };
                    (neg, 0_i128)
                }
                structure::BinaryPolarity::Zero => (coeff, coeff),
            };
            let Some(next_shift) = lit_shift.checked_add(delta_shift) else {
                shift_ok = false;
                break;
            };
            lit_shift = next_shift;
            weights.push(weight);
        }
        if !shift_ok {
            continue;
        }
        let Some(total_shift) = fixed_shift.checked_add(lit_shift) else {
            continue;
        };
        let mut eff_lo = match row_sides.exact_lower().map(i128::from) {
            Some(l) => match l.checked_sub(total_shift) {
                Some(v) => Some(v),
                None => continue,
            },
            None => None,
        };
        let mut eff_hi = match row_sides.exact_upper().map(i128::from) {
            Some(u) => match u.checked_sub(total_shift) {
                Some(v) => Some(v),
                None => continue,
            },
            None => None,
        };

        let mut gcd = a_x.unsigned_abs();
        for &w in &weights {
            gcd = integer::gcd_u128(gcd, w.unsigned_abs());
        }
        if gcd > 1
            && let Ok(g_i128) = i128::try_from(gcd)
            && eff_lo.is_none_or(|l| l % g_i128 == 0)
            && eff_hi.is_none_or(|u| u % g_i128 == 0)
        {
            a_x /= g_i128;
            for w in &mut weights {
                *w /= g_i128;
            }
            eff_lo = eff_lo.map(|l| l / g_i128);
            eff_hi = eff_hi.map(|u| u / g_i128);
        }

        let target_is_int = target_def.integrality() == column::Integrality::Integer;
        let lo_y = target_sides.exact_lower().map(i128::from);
        let hi_y = target_sides.exact_upper().map(i128::from);
        let (min_cy, max_cy) = if a_x > 0 {
            (
                lo_y.zip(target_sides.exact_lower())
                    .and_then(|(v, raw)| Some((a_x.checked_mul(v)?, domain::Side::Lower, raw))),
                hi_y.zip(target_sides.exact_upper())
                    .and_then(|(v, raw)| Some((a_x.checked_mul(v)?, domain::Side::Upper, raw))),
            )
        } else {
            (
                hi_y.zip(target_sides.exact_upper())
                    .and_then(|(v, raw)| Some((a_x.checked_mul(v)?, domain::Side::Upper, raw))),
                lo_y.zip(target_sides.exact_lower())
                    .and_then(|(v, raw)| Some((a_x.checked_mul(v)?, domain::Side::Lower, raw))),
            )
        };

        let clique_premise = rec.support.and_then(|crow| {
            let c_sides = env.relaxation.row_sides.get(crow.slot())?;
            if let Some(hi) = c_sides.exact_upper() {
                Some((
                    pf::RowPremise::problem(crow, domain::Side::Upper, 1, hi),
                    1_i128,
                ))
            } else {
                c_sides.exact_lower().map(|lo| {
                    (
                        pf::RowPremise::problem(crow, domain::Side::Lower, 1, lo),
                        1_i128,
                    )
                })
            }
        });

        let build_rows = |side: domain::Side| -> Option<Vec<(pf::RowPremise, i128)>> {
            let bound_val = match side {
                domain::Side::Upper => row_sides.exact_upper()?,
                domain::Side::Lower => row_sides.exact_lower()?,
            };
            let mut r = vec![(pf::RowPremise::problem(row_id, side, 1, bound_val), 1_i128)];
            if let Some(cp) = clique_premise {
                r.push(cp);
            }
            Some(r)
        };

        if let Some(u) = eff_hi
            && let Some(base_rows) = build_rows(domain::Side::Upper)
        {
            let spec = TargetBoundSpec {
                col: link.target,
                is_int: target_is_int,
                coeff: a_x,
                min_cy,
                max_cy,
            };
            emit_upper_gub_form(
                env,
                GubFormInput {
                    clique: rec,
                    spec,
                    upper: u,
                    weights: &weights,
                    rows: &base_rows,
                    fixed_cols: &fixed_cols,
                    validity_scope: joined,
                    min_viol,
                    min_eff,
                },
                found,
            );
        }
        if let Some(l) = eff_lo
            && let (Some(neg_c), Some(neg_l)) = (a_x.checked_neg(), l.checked_neg())
            && let Some(base_rows) = build_rows(domain::Side::Lower)
        {
            let neg_weights: Option<Vec<i128>> = weights.iter().map(|w| w.checked_neg()).collect();
            if let Some(neg_w) = neg_weights {
                let flipped_min = max_cy.and_then(|(v, s, raw)| Some((v.checked_neg()?, s, raw)));
                let flipped_max = min_cy.and_then(|(v, s, raw)| Some((v.checked_neg()?, s, raw)));
                let spec = TargetBoundSpec {
                    col: link.target,
                    is_int: target_is_int,
                    coeff: neg_c,
                    min_cy: flipped_min,
                    max_cy: flipped_max,
                };
                emit_upper_gub_form(
                    env,
                    GubFormInput {
                        clique: rec,
                        spec,
                        upper: neg_l,
                        weights: &neg_w,
                        rows: &base_rows,
                        fixed_cols: &fixed_cols,
                        validity_scope: joined,
                        min_viol,
                        min_eff,
                    },
                    found,
                );
            }
        }
    }
}

fn push_gub_literal_term(
    env: &separate::SeparationEnv<'_>,
    lit: structure::BinaryLiteral,
    coeff: i128,
    raw_terms: &mut Vec<(column::Id, i128)>,
    final_upper: &mut i128,
    cols: &mut Vec<(pf::ColumnPremise, i128)>,
) -> Option<()> {
    if coeff == 0 {
        return Some(());
    }
    let (lt, lc) = separate::literal_restore(lit, coeff)?;
    *final_upper = final_upper.checked_sub(lc)?;
    raw_terms.push(lt);
    let is_neg = lit.polarity == structure::BinaryPolarity::Zero;
    separate::push_local_binary_premises(env.model.problem, lit.column, is_neg, coeff.abs(), cols);
    Some(())
}

fn emit_upper_gub_form(
    env: &separate::SeparationEnv<'_>,
    input: GubFormInput<'_>,
    found: &mut Vec<cut::Cut>,
) {
    let GubFormInput {
        clique,
        spec,
        upper,
        weights,
        rows,
        fixed_cols,
        validity_scope,
        min_viol,
        min_eff,
    } = input;

    // Emit direct clique-literal elimination when minimum `c * y` already exceeds `upper + w_j`.
    if let Some((min_cy, min_side, min_raw)) = spec.min_cy {
        for (&lit, &w_j) in clique.members.iter().zip(weights.iter()) {
            let Some(rhs_j) = upper.checked_add(w_j) else {
                continue;
            };
            if min_cy <= rhs_j {
                continue;
            }
            let Some(((lit_col, lit_coeff), lit_const)) = separate::literal_restore(lit, 1) else {
                continue;
            };
            let Some(fix_upper) = 0_i128.checked_sub(lit_const) else {
                continue;
            };
            let Some(deriv) = exact::Derivation::raw_exact(vec![(lit_col, lit_coeff)], fix_upper)
            else {
                continue;
            };
            let mut cols = fixed_cols.to_vec();
            cols.push((pf::ColumnPremise::new(spec.col, min_side, min_raw), 1_i128));
            let is_neg = lit.polarity == structure::BinaryPolarity::Zero;
            separate::push_local_binary_premises(
                env.model.problem,
                lit.column,
                is_neg,
                1,
                &mut cols,
            );
            let proof = pf::CutProof::combined(
                validity_scope,
                pf::CombinedProof::new(rows.to_vec(), cols, 1, pf::RoundMode::IntegerRounded),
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
                if viol.is_finite() && viol >= min_viol && eff.is_finite() && eff >= min_eff {
                    found.push(cut);
                }
            }
        }
    }

    let c_abs = spec.coeff.abs();
    if c_abs == 0 {
        return;
    }
    let y_sign = if spec.coeff > 0 { 1_i128 } else { -1_i128 };
    let cap_tightens_any = spec.max_cy.is_some_and(|(u_y, _, _)| {
        u_y < upper
            || weights
                .iter()
                .any(|&w_j| upper.checked_add(w_j).is_some_and(|v| u_y < v))
    });
    if !(spec.is_int && c_abs > 1) && !cap_tightens_any {
        return;
    }

    let effective_cap = |raw: i128, used_flag: &mut bool| -> i128 {
        let capped = match spec.max_cy {
            Some((u_y, _, _)) if u_y < raw => {
                *used_flag = true;
                u_y
            }
            _ => raw,
        };
        if spec.is_int {
            capped.div_euclid(c_abs)
        } else {
            capped
        }
    };

    let y_coeff = if spec.is_int { y_sign } else { spec.coeff };
    let mut raw_terms = Vec::with_capacity(clique.members.len().saturating_add(1));
    raw_terms.push((spec.col, y_coeff));
    let mut cols = fixed_cols.to_vec();
    let mut used_max_bound = false;
    let base_rhs = match clique.sense {
        structure::CliqueSense::ExactlyOne => 0_i128,
        structure::CliqueSense::AtMostOne => effective_cap(upper, &mut used_max_bound),
    };
    let mut final_upper = base_rhs;
    for (&lit, &w_j) in clique.members.iter().zip(weights.iter()) {
        let Some(u_sum) = upper.checked_add(w_j) else {
            return;
        };
        let eff_j = effective_cap(u_sum, &mut used_max_bound);
        let Some(delta) = eff_j.checked_sub(base_rhs) else {
            return;
        };
        let Some(neg_delta) = delta.checked_neg() else {
            return;
        };
        if push_gub_literal_term(
            env,
            lit,
            neg_delta,
            &mut raw_terms,
            &mut final_upper,
            &mut cols,
        )
        .is_none()
        {
            return;
        }
    }

    if used_max_bound && let Some((_, max_side, max_raw)) = spec.max_cy {
        cols.push((pf::ColumnPremise::new(spec.col, max_side, max_raw), 1));
    }

    let Some(deriv) = exact::Derivation::raw_exact(raw_terms, final_upper) else {
        return;
    };
    let round_mode = if spec.is_int {
        pf::RoundMode::IntegerRounded
    } else {
        pf::RoundMode::Exact
    };
    let proof = pf::CutProof::combined(
        validity_scope,
        pf::CombinedProof::new(rows.to_vec(), cols, 1, round_mode),
    );
    if let Some(cut) =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Implied, env, &[], proof)
        && cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM)
    {
        let viol = cut.activity(env.relaxation.point) - (cut.upper() as f64);
        let eff = cut.efficacy(env.relaxation.point);
        if viol.is_finite() && viol >= min_viol && eff.is_finite() && eff >= min_eff {
            found.push(cut);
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
