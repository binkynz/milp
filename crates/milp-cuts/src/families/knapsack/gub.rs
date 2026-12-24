//! GUB-partitioned DP-exact clique-lifted 0-1 knapsack cover cuts.
//!
//! # References
//!
//! - Ellis L. Johnson, Manfred W. Padberg (1981). A note on the knapsack problem with special
//!   ordered sets. Operations Research Letters 1(1):18-22.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1998). Lifted cover inequalities
//!   for 0-1 integer programs: computation. INFORMS Journal on Computing 10(4):427-437.

mod dp;
mod lift;

use std::collections::{BTreeMap, BTreeSet};

use milp_core::space::validity;
use milp_model::kernel::cut;
use milp_model::kernel::structure;

use crate::env as separate;
use crate::families::knapsack;

#[derive(Clone, Debug)]
struct GubGroup {
    items: Vec<(structure::BinaryLiteral, i128)>,
    clique_idx: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GubRepMode {
    MaxLp,
    MaxActiveWeight,
}

struct GubCoverInput<'a> {
    cand_indices: &'a [usize],
    f1: &'a [(structure::BinaryLiteral, i128)],
    capacity: i128,
    rep_mode: GubRepMode,
    cover_order: knapsack::CoverOrder,
}

#[derive(Clone, Copy)]
struct GubCandidate {
    g_idx: usize,
    rep_pos: usize,
    rep_lit: structure::BinaryLiteral,
    rep_w: i128,
    group_lp: f64,
}

pub(super) fn separate_gub_knapsack(
    env: &separate::SeparationEnv<'_>,
    base_lookup: &mut separate::SupportBaseLookup<'_>,
    knapsack_data: &knapsack::BinaryKnapsack,
    weights: &[(structure::BinaryLiteral, i128)],
    capacity: i128,
    work: &mut u64,
    consider: &mut impl FnMut(Option<cut::Cut>),
) {
    if capacity < 0 || env.is_cancelled() || *work >= env.control.budget {
        return;
    }
    let Some(groups) = build_gub_groups(env, knapsack_data.validity, weights) else {
        return;
    };

    let cfg = env.control.settings.knapsack;
    let fix_tol = crate::settings::ppm_to_f64(cfg.fix_tol);
    let max_f1 = cfg.max_f1.as_usize();

    let mut multi_groups: Vec<usize> = Vec::new();
    let mut single_f1_cand: Vec<(usize, (structure::BinaryLiteral, i128))> = Vec::new();
    let mut single_frac: Vec<(usize, (structure::BinaryLiteral, i128))> = Vec::new();
    for (g_idx, group) in groups.iter().enumerate() {
        if group.items.len() >= 2 {
            multi_groups.push(g_idx);
        } else if let Some(&(lit, w)) = group.items.first() {
            if separate::literal_value(lit, env.relaxation.point) > 1.0 - fix_tol {
                single_f1_cand.push((g_idx, (lit, w)));
            } else {
                single_frac.push((g_idx, (lit, w)));
            }
        }
    }

    let mut scratch = lift::GubLiftScratch::default();
    let mut cand_group_indices: Vec<usize> = Vec::with_capacity(groups.len());

    if !single_f1_cand.is_empty() {
        let multi_max_sum: i128 = multi_groups
            .iter()
            .filter_map(|&gi| groups.get(gi))
            .map(|g| g.items.iter().map(|&(_, w)| w).max().unwrap_or(0))
            .fold(0_i128, i128::saturating_add);
        let single_sum: i128 = single_frac
            .iter()
            .chain(single_f1_cand.iter())
            .fold(0_i128, |acc, &(_, (_, w))| acc.saturating_add(w));
        let base_rem_max_sum = multi_max_sum.saturating_add(single_sum);
        let mut f1_items = Vec::with_capacity(single_f1_cand.len().min(max_f1));
        let mut f1_sorted: Vec<(f64, usize, (structure::BinaryLiteral, i128))> =
            Vec::with_capacity(single_f1_cand.len());

        for fix_order in [
            knapsack::FixOrder::AscendingWeight,
            knapsack::FixOrder::DescendingRatio,
        ] {
            f1_sorted.clear();
            match fix_order {
                knapsack::FixOrder::AscendingWeight => {
                    for &(gi, (lit, w)) in &single_f1_cand {
                        f1_sorted.push((0.0, gi, (lit, w)));
                    }
                    f1_sorted.sort_by(|l, r| l.2.1.cmp(&r.2.1).then_with(|| l.2.0.cmp(&r.2.0)));
                }
                knapsack::FixOrder::DescendingRatio => {
                    for &(gi, (lit, w)) in &single_f1_cand {
                        let ratio = (1.0 - separate::literal_value(lit, env.relaxation.point))
                            .max(0.0)
                            / (w as f64);
                        f1_sorted.push((ratio, gi, (lit, w)));
                    }
                    f1_sorted.sort_by(|l, r| {
                        r.0.total_cmp(&l.0)
                            .then_with(|| l.2.1.cmp(&r.2.1))
                            .then_with(|| l.2.0.cmp(&r.2.0))
                    });
                }
            }
            let mut rem_max_sum = base_rem_max_sum;
            let mut res_cap = capacity;
            f1_items.clear();
            cand_group_indices.clear();
            cand_group_indices.extend_from_slice(&multi_groups);
            for &(gi, _) in &single_frac {
                cand_group_indices.push(gi);
            }
            for &(_, gi, (lit, w)) in &f1_sorted {
                if f1_items.len() < max_f1
                    && w <= res_cap
                    && let Some(next_cap) = res_cap.checked_sub(w)
                    && rem_max_sum.saturating_sub(w) > next_cap
                {
                    f1_items.push((lit, w));
                    res_cap = next_cap;
                    rem_max_sum = rem_max_sum.saturating_sub(w);
                } else {
                    cand_group_indices.push(gi);
                }
            }
            cand_group_indices.sort_unstable();
            if !f1_items.is_empty() {
                for rep_mode in [GubRepMode::MaxLp, GubRepMode::MaxActiveWeight] {
                    for cover_order in [knapsack::CoverOrder::Density, knapsack::CoverOrder::Value]
                    {
                        if env.is_cancelled() || *work >= env.control.budget {
                            return;
                        }
                        consider(lift::lift_gub_cover(
                            env,
                            base_lookup,
                            knapsack_data,
                            &groups,
                            GubCoverInput {
                                cand_indices: &cand_group_indices,
                                f1: &f1_items,
                                capacity: res_cap,
                                rep_mode,
                                cover_order,
                            },
                            &mut scratch,
                            work,
                        ));
                    }
                }
            }
        }
    }

    cand_group_indices.clear();
    cand_group_indices.extend(0..groups.len());
    for rep_mode in [GubRepMode::MaxLp, GubRepMode::MaxActiveWeight] {
        for cover_order in [knapsack::CoverOrder::Density, knapsack::CoverOrder::Value] {
            if env.is_cancelled() || *work >= env.control.budget {
                return;
            }
            consider(lift::lift_gub_cover(
                env,
                base_lookup,
                knapsack_data,
                &groups,
                GubCoverInput {
                    cand_indices: &cand_group_indices,
                    f1: &[],
                    capacity,
                    rep_mode,
                    cover_order,
                },
                &mut scratch,
                work,
            ));
        }
    }
}

fn build_gub_groups(
    env: &separate::SeparationEnv<'_>,
    knapsack_validity: validity::Validity,
    weights: &[(structure::BinaryLiteral, i128)],
) -> Option<Vec<GubGroup>> {
    if weights.len() < 2 || env.model.structure.cliques.records().is_empty() {
        return None;
    }
    let lit_to_idx: BTreeMap<structure::BinaryLiteral, usize> = weights
        .iter()
        .enumerate()
        .map(|(idx, &(lit, _))| (lit, idx))
        .collect();
    let mut cand_cliques: BTreeSet<usize> = BTreeSet::new();
    for &(lit, _) in weights {
        for &cid in env.model.structure.cliques.cliques_of(lit.column) {
            cand_cliques.insert(cid);
        }
    }
    if cand_cliques.is_empty() {
        return None;
    }

    let mut ranked: Vec<(usize, f64, usize, Vec<usize>)> = Vec::new();
    for cid in cand_cliques {
        let Some(rec) = env.model.structure.cliques.records().get(cid) else {
            continue;
        };
        if !structure::is_valid_at(rec.validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        if separate::join_validity(knapsack_validity, rec.validity, env.scope.lineage).is_none() {
            continue;
        }
        let mut overlap = Vec::new();
        let mut lp_sum = 0.0_f64;
        for &member in &rec.members {
            if let Some(&idx) = lit_to_idx.get(&member) {
                overlap.push(idx);
                lp_sum += separate::literal_value(member, env.relaxation.point);
            }
        }
        overlap.sort_unstable();
        overlap.dedup();
        if overlap.len() >= 2 {
            ranked.push((overlap.len(), lp_sum, cid, overlap));
        }
    }
    if ranked.is_empty() {
        return None;
    }
    ranked.sort_by(|l, r| {
        r.0.cmp(&l.0)
            .then_with(|| r.1.total_cmp(&l.1))
            .then_with(|| l.2.cmp(&r.2))
    });

    let mut assigned = vec![false; weights.len()];
    let mut groups: Vec<GubGroup> = Vec::new();
    for (_, _, cid, overlap) in ranked {
        let mut free_items = Vec::new();
        for idx in overlap {
            if !assigned.get(idx).copied().unwrap_or(true)
                && let Some(&pair) = weights.get(idx)
            {
                free_items.push((idx, pair));
            }
        }
        if free_items.len() >= 2 {
            for (idx, _) in &free_items {
                if let Some(slot) = assigned.get_mut(*idx) {
                    *slot = true;
                }
            }
            groups.push(GubGroup {
                items: free_items.into_iter().map(|(_, p)| p).collect(),
                clique_idx: Some(cid),
            });
        }
    }
    if groups.is_empty() {
        return None;
    }
    for (idx, &pair) in weights.iter().enumerate() {
        if !assigned.get(idx).copied().unwrap_or(true) {
            groups.push(GubGroup {
                items: vec![pair],
                clique_idx: None,
            });
        }
    }

    Some(groups)
}

fn select_minimal_cover(
    point: &[f64],
    groups: &[GubGroup],
    input: &GubCoverInput<'_>,
    fix_tol: f64,
    cands: &mut Vec<GubCandidate>,
    taken: &mut Vec<GubCandidate>,
    minimal: &mut Vec<GubCandidate>,
) -> Option<()> {
    cands.clear();
    for &g_idx in input.cand_indices {
        let group = groups.get(g_idx)?;
        if group.items.is_empty() {
            continue;
        }
        let mut group_lp = 0.0_f64;
        let mut best_rep: Option<(bool, f64, i128, usize, structure::BinaryLiteral)> = None;
        for (pos, &(lit, w)) in group.items.iter().enumerate() {
            let lp = separate::literal_value(lit, point);
            group_lp += lp;
            let active = lp > fix_tol;
            let better = best_rep
                .as_ref()
                .is_none_or(|&(b_act, b_lp, b_w, _, b_lit)| match input.rep_mode {
                    GubRepMode::MaxLp => {
                        lp.total_cmp(&b_lp) == std::cmp::Ordering::Greater
                            || (lp.total_cmp(&b_lp) == std::cmp::Ordering::Equal
                                && (w > b_w || (w == b_w && lit < b_lit)))
                    }
                    GubRepMode::MaxActiveWeight => {
                        (active, w).cmp(&(b_act, b_w)) == std::cmp::Ordering::Greater
                            || (active == b_act
                                && w == b_w
                                && (lp.total_cmp(&b_lp) == std::cmp::Ordering::Greater
                                    || (lp.total_cmp(&b_lp) == std::cmp::Ordering::Equal
                                        && lit < b_lit)))
                    }
                });
            if better {
                best_rep = Some((active, lp, w, pos, lit));
            }
        }
        let (_, _, rep_w, rep_pos, rep_lit) = best_rep?;
        cands.push(GubCandidate {
            g_idx,
            rep_pos,
            rep_lit,
            rep_w,
            group_lp,
        });
    }

    match input.cover_order {
        knapsack::CoverOrder::Density => cands.sort_by(|l, r| {
            let lr = (1.0 - l.group_lp).max(0.0) / (l.rep_w as f64);
            let rr = (1.0 - r.group_lp).max(0.0) / (r.rep_w as f64);
            lr.total_cmp(&rr).then_with(|| l.rep_lit.cmp(&r.rep_lit))
        }),
        knapsack::CoverOrder::Value => cands.sort_by(|l, r| {
            r.group_lp
                .total_cmp(&l.group_lp)
                .then_with(|| r.rep_w.cmp(&l.rep_w))
                .then_with(|| l.rep_lit.cmp(&r.rep_lit))
        }),
    }

    taken.clear();
    let mut taken_sum = 0_i128;
    for &cand in cands.iter() {
        if taken_sum > input.capacity {
            break;
        }
        taken_sum = taken_sum.checked_add(cand.rep_w)?;
        taken.push(cand);
    }
    if taken_sum <= input.capacity {
        return None;
    }

    taken.sort_by(|l, r| {
        l.group_lp
            .total_cmp(&r.group_lp)
            .then_with(|| r.rep_w.cmp(&l.rep_w))
            .then_with(|| l.rep_lit.cmp(&r.rep_lit))
    });
    let mut total = taken_sum;
    minimal.clear();
    for &item in taken.iter() {
        let next = total.checked_sub(item.rep_w)?;
        if next > input.capacity {
            total = next;
        } else {
            minimal.push(item);
        }
    }

    Some(())
}

fn fill_sorted_items_desc(
    items: &[(structure::BinaryLiteral, i128)],
    point: &[f64],
    lp_buf: &mut Vec<(f64, structure::BinaryLiteral, i128)>,
    skip_pos: Option<usize>,
) {
    lp_buf.clear();
    lp_buf.reserve(items.len());
    for (pos, &(lit, w)) in items.iter().enumerate() {
        if skip_pos != Some(pos) {
            lp_buf.push((separate::literal_value(lit, point), lit, w));
        }
    }
    lp_buf.sort_by(|l, r| {
        r.0.total_cmp(&l.0)
            .then_with(|| r.2.cmp(&l.2))
            .then_with(|| l.1.cmp(&r.1))
    });
}

fn split_active_and_f0(
    lp_buf: &[(f64, structure::BinaryLiteral, i128)],
    has_f1: bool,
    fix_tol: f64,
    active_out: &mut Vec<(structure::BinaryLiteral, i128)>,
    f0_out: &mut Vec<(structure::BinaryLiteral, i128)>,
) {
    active_out.clear();
    f0_out.clear();
    if has_f1 {
        for &(lp, lit, w) in lp_buf {
            if lp >= fix_tol {
                active_out.push((lit, w));
            } else {
                f0_out.push((lit, w));
            }
        }
    } else {
        active_out.reserve(lp_buf.len());
        for &(_, lit, w) in lp_buf {
            active_out.push((lit, w));
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, problem};
    use milp_model::kernel::{cut, cut_proof as cp, model, structure};

    use crate::env as separate;
    use crate::families::knapsack;
    use crate::{exact, settings};

    fn build_gub_problem(
        weights: &[i64],
        capacity: i64,
        cliques: &[Vec<usize>],
    ) -> (problem::Problem, constraint::Id, Vec<constraint::Id>) {
        let mut b = builder::Builder::new();
        let vars: Vec<_> = (0..weights.len())
            .map(|_| b.add_binary().expect("bin"))
            .collect();
        let k_terms: Vec<_> = vars.iter().copied().zip(weights.iter().copied()).collect();
        let k_row = b
            .add_linear_domain(
                k_terms,
                domain::Range::AtMost(capacity),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("knapsack row");
        let mut c_rows = Vec::with_capacity(cliques.len());
        for (i, group) in cliques.iter().enumerate() {
            let terms: Vec<_> = group
                .iter()
                .map(|&idx| (*vars.get(idx).expect("var"), 1_i64))
                .collect();
            let cid = b
                .add_linear_domain(
                    terms,
                    domain::Range::AtMost(1),
                    constraint::Origin::Model(constraint::Tag::new(
                        u32::try_from(i + 1).expect("tag"),
                    )),
                )
                .expect("clique row");
            c_rows.push(cid);
        }
        b.objective(vars.iter().map(|&v| (v, 1)).collect())
            .expect("obj");
        (b.build().expect("prob"), k_row, c_rows)
    }

    fn prepare_env_data(
        prob: &problem::Problem,
    ) -> (
        structure::Structure,
        Vec<exact::BoundSides>,
        Vec<exact::BoundSides>,
        Vec<separate::BaseInequality>,
    ) {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let km = model::Model::from_problem(prob).expect("model");
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let col_sides = exact::read_col_bound_sides(prob);
        let row_sides = exact::read_row_bound_sides(prob);
        let bases = separate::collect_base_inequalities(prob, &row_sides, prob.validity());
        (st, col_sides, row_sides, bases)
    }

    fn binary_knapsack_from_row(
        prob: &problem::Problem,
        k_row: constraint::Id,
        weights: &[i64],
        capacity: i64,
    ) -> (
        knapsack::BinaryKnapsack,
        Vec<(structure::BinaryLiteral, i128)>,
    ) {
        let w_lits: Vec<_> = weights
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let col = problem::column::Id::new(u32::try_from(i).expect("slot"));
                (
                    structure::BinaryLiteral::new(col, structure::BinaryPolarity::One),
                    i128::from(w),
                )
            })
            .collect();
        let data = knapsack::BinaryKnapsack {
            weights: w_lits.clone(),
            capacity: i128::from(capacity),
            row_premises: vec![(
                cp::RowPremise::problem(k_row, domain::Side::Upper, 1, capacity),
                1,
            )],
            bound_premises: Vec::new(),
            validity: prob.validity(),
        };
        (data, w_lits)
    }

    fn feasible_assignments(
        weights: &[i64],
        capacity: i64,
        cliques: &[Vec<usize>],
    ) -> Vec<Vec<i128>> {
        let n = weights.len();
        let mut out = Vec::new();
        for mask in 0..(1_usize << n) {
            let x: Vec<i128> = (0..n).map(|i| i128::from(((mask >> i) & 1) != 0)).collect();
            let k_sum: i128 = x
                .iter()
                .zip(weights.iter())
                .map(|(&xi, &wi)| xi * i128::from(wi))
                .sum();
            if k_sum > i128::from(capacity) {
                continue;
            }
            let cliques_ok = cliques.iter().all(|g| {
                g.iter()
                    .map(|&idx| x.get(idx).copied().expect("x"))
                    .sum::<i128>()
                    <= 1
            });
            if cliques_ok {
                out.push(x);
            }
        }
        out
    }

    fn cut_lp_violation(c: &cut::Cut, point: &[f64]) -> f64 {
        let lhs: f64 = c
            .terms()
            .iter()
            .map(|&(col, coeff)| (coeff as f64) * point.get(col.slot()).copied().expect("point"))
            .sum();
        lhs - (c.upper() as f64)
    }

    #[test]
    fn gub_knapsack_emits_valid_violated_cut_with_f1_down_lifting_and_handles_edges() {
        // 3x0 + 4x1 + 3x2 + 4x3 + 2x4 <= 5
        // GUB cliques: x0 + x1 <= 1, x2 + x3 <= 1; singleton x4 fixed at LP = 1.0 (F1 path).
        let weights = [3_i64, 4, 3, 4, 2];
        let capacity = 5_i64;
        let cliques = vec![vec![0, 1], vec![2, 3]];
        let (prob, k_row, _c_rows) = build_gub_problem(&weights, capacity, &cliques);
        let (st, col_sides, row_sides, bases) = prepare_env_data(&prob);
        let (k_data, w_lits) = binary_knapsack_from_row(&prob, k_row, &weights, capacity);
        let point = vec![0.4, 0.5, 0.4, 0.5, 1.0];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(
            settings::CutSettings::default(),
            64_000,
            None,
        ));

        let run = || {
            let mut lookup = separate::SupportBaseLookup::new(
                prob.constraints().len(),
                separate::BaseSlices::new(&bases),
            );
            let mut work = 0_u64;
            let mut emitted = Vec::new();
            super::separate_gub_knapsack(
                &env,
                &mut lookup,
                &k_data,
                &w_lits,
                i128::from(capacity),
                &mut work,
                &mut |cand| {
                    if let Some(c) = cand {
                        emitted.push(c);
                    }
                },
            );
            emitted
        };

        let cuts1 = run();
        let cuts2 = run();
        assert!(!cuts1.is_empty(), "expected at least one GUB knapsack cut");
        assert_eq!(cuts1, cuts2, "GUB separation must be deterministic");

        let feas = feasible_assignments(&weights, capacity, &cliques);
        assert!(!feas.is_empty());
        let mut saw_violated = false;
        for c in &cuts1 {
            for x in &feas {
                assert!(
                    c.satisfies_exact(x),
                    "GUB cut {c:?} cut off feasible assignment {x:?}"
                );
            }
            if cut_lp_violation(c, &point) > 1e-6 {
                saw_violated = true;
            }
        }
        assert!(saw_violated, "expected a GUB cut violated by LP point");

        // Edge: negative capacity emits nothing.
        let mut neg_cuts = Vec::new();
        let mut lookup = separate::SupportBaseLookup::new(
            prob.constraints().len(),
            separate::BaseSlices::new(&bases),
        );
        let mut work = 0_u64;
        super::separate_gub_knapsack(
            &env,
            &mut lookup,
            &k_data,
            &w_lits,
            -1,
            &mut work,
            &mut |cand| {
                if let Some(c) = cand {
                    neg_cuts.push(c);
                }
            },
        );
        assert!(neg_cuts.is_empty());

        // Edge: zero budget emits nothing.
        let zero_env = env.with_control(separate::PassControl::new(
            settings::CutSettings::default(),
            0,
            None,
        ));
        let mut zero_cuts = Vec::new();
        let mut lookup0 = separate::SupportBaseLookup::new(
            prob.constraints().len(),
            separate::BaseSlices::new(&bases),
        );
        let mut work0 = 0_u64;
        super::separate_gub_knapsack(
            &zero_env,
            &mut lookup0,
            &k_data,
            &w_lits,
            i128::from(capacity),
            &mut work0,
            &mut |cand| {
                if let Some(c) = cand {
                    zero_cuts.push(c);
                }
            },
        );
        assert!(zero_cuts.is_empty());

        // Edge: problem with no cliques returns None from build_gub_groups.
        let (no_clq_prob, no_clq_row, _) = build_gub_problem(&weights, capacity, &[]);
        let (no_clq_st, no_clq_cs, no_clq_rs, _) = prepare_env_data(&no_clq_prob);
        let (no_clq_data, no_clq_wlits) =
            binary_knapsack_from_row(&no_clq_prob, no_clq_row, &weights, capacity);
        let no_clq_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&no_clq_prob, &no_clq_st),
            separate::RelaxationState::new(&no_clq_cs, &no_clq_rs, &point),
            separate::SeparationScope::root(no_clq_prob.validity(), objective::LevelId::new(0)),
        );
        assert!(
            super::build_gub_groups(&no_clq_env, no_clq_data.validity, &no_clq_wlits).is_none()
        );
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(32))]

        #[test]
        fn gub_knapsack_cuts_are_valid_against_brute_force_and_deterministic(
            w0 in 2_i64..=9,
            w1 in 2_i64..=9,
            w2 in 2_i64..=9,
            w3 in 2_i64..=9,
            w4 in 1_i64..=7,
            w5 in 1_i64..=7,
            capacity in 3_i64..=14,
            pts in prop::array::uniform6(0_u8..=10),
        ) {
            let weights = [w0, w1, w2, w3, w4, w5];
            let cliques = vec![vec![0, 1], vec![2, 3]];
            let (prob, k_row, _) = build_gub_problem(&weights, capacity, &cliques);
            let (st, col_sides, row_sides, bases) = prepare_env_data(&prob);
            let (k_data, w_lits) = binary_knapsack_from_row(&prob, k_row, &weights, capacity);
            let point: Vec<f64> = pts.iter().map(|&p| f64::from(p) / 10.0).collect();
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_control(separate::PassControl::new(
                settings::CutSettings::default(),
                64_000,
                None,
            ));

            let run = || {
                let mut lookup = separate::SupportBaseLookup::new(prob.constraints().len(), separate::BaseSlices::new(&bases));
                let mut work = 0_u64;
                let mut out = Vec::new();
                super::separate_gub_knapsack(
                    &env,
                    &mut lookup,
                    &k_data,
                    &w_lits,
                    i128::from(capacity),
                    &mut work,
                    &mut |cand| {
                        if let Some(c) = cand {
                            out.push(c);
                        }
                    },
                );
                out
            };
            let cuts1 = run();
            let cuts2 = run();
            prop_assert_eq!(&cuts1, &cuts2);

            let feas = feasible_assignments(&weights, capacity, &cliques);
            for c in &cuts1 {
                for x in &feas {
                    prop_assert!(
                        c.satisfies_exact(x),
                        "GUB cut {:?} cut off feasible assignment {:?}",
                        c,
                        x
                    );
                }
            }
        }
    }
}
