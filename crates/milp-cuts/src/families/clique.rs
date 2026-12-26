//! Violated binary clique, greedy conflict-lifted clique, and odd-cycle inequalities.
//!
//! # References
//!
//! - Manfred W. Padberg (1973). On the facial structure of set packing polyhedra. Mathematical
//!   Programming 5(1):199-215.
//! - Karla L. Hoffman, Manfred W. Padberg (1993). Solving airline crew scheduling problems by
//!   branch-and-cut. Management Science 39(6):657-682.
//! - Alper Atamtürk, George L. Nemhauser, Martin W. P. Savelsbergh (2000). Conflict graphs in
//!   solving integer programming problems. European Journal of Operational Research 121(1):40-55.

mod emit;
mod graph;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::space::validity;
use milp_core::util;
use milp_model::kernel::structure;

use crate::env as separate;

/// Most two-literal cliques (`x <= y` edges) emitted per call. A shared literal can violate
/// hundreds of near-orthogonal edges at once, which would otherwise fill the round's cut cap.
const MAX_EDGE_CUTS: usize = 16;

/// Separates violated clique, conflict-lifted clique, and odd-cycle cuts over
/// [`structure::Structure`] and binary packing bases.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }

    let mut work = 0_u64;
    let Some(graph) = graph::ConflictAdj::from_structure_and_bases(env, bases, &mut work) else {
        return separate::SeparationResult::cancelled(Vec::new(), work);
    };
    let mut sink = emit::CutSink::new(env);
    separate_stored(&graph, &mut sink, &mut work);

    let candidates = fractional_literals(env, &graph, sink.min_violation);
    separate_lifted(&graph, &candidates, &mut sink, &mut work);
    if !env.must_stop(work) {
        emit::separate_odd_cycles(&graph, &candidates, &mut sink, &mut work);
    }

    if env.is_cancelled() {
        separate::SeparationResult::cancelled(sink.cuts, work)
    } else {
        separate::SeparationResult::completed(sink.cuts, work)
    }
}

/// Emits the violated cliques stored in the graph. Violated edges wait until every clique is
/// scanned so the cap keeps the most violated ones.
fn separate_stored(graph: &graph::ConflictAdj, sink: &mut emit::CutSink<'_>, work: &mut u64) {
    let env = sink.env;
    let mut edges: Vec<(f64, validity::Validity, &graph::IndexedClique)> = Vec::new();
    for entry in &graph.cliques {
        if env.must_stop(*work) {
            break;
        }
        *work = work.saturating_add(1);
        let Some(scope) = env.join_scope(entry.validity) else {
            continue;
        };
        let sum = env.literal_sum(&entry.members);
        if sum <= 1.0 + sink.min_violation {
            continue;
        }
        if entry.members.len() == 2 {
            edges.push((sum, scope, entry));
        } else {
            sink.emit_stored(entry, scope);
        }
    }

    edges.sort_by(|l, r| {
        r.0.total_cmp(&l.0)
            .then_with(|| l.2.members.cmp(&r.2.members))
    });
    let mut emitted = 0_usize;
    for (_, scope, entry) in edges {
        if emitted >= MAX_EDGE_CUTS || env.is_cancelled() {
            break;
        }
        if sink.emit_stored(entry, scope) {
            emitted += 1;
        }
    }
}

/// Literal with a positive value at the relaxation point.
#[derive(Clone, Copy)]
struct Candidate<'g> {
    lit: structure::BinaryLiteral,
    value: f64,
    /// Graph cliques containing `lit`.
    cliques: &'g [u32],
}

/// Graph literals above `min_violation`, by descending value.
fn fractional_literals<'g>(
    env: &separate::SeparationEnv<'_>,
    graph: &'g graph::ConflictAdj,
    min_violation: f64,
) -> Vec<Candidate<'g>> {
    let mut candidates: Vec<Candidate<'g>> = graph
        .lit_to_cliques
        .iter()
        .map(|(&lit, cliques)| Candidate {
            lit,
            value: separate::literal_value(lit, env.relaxation.point),
            cliques,
        })
        .filter(|cand| cand.value > min_violation)
        .collect();
    util::sort_by_score_desc(&mut candidates, |cand| cand.value, |cand| cand.lit);

    candidates
}

/// Pair of conflicting candidates that seeds a greedy clique.
struct SeedEdge<'g> {
    weight: f64,
    ends: [Candidate<'g>; 2],
    scope: validity::Validity,
}

/// Collects every pair of candidates that shares a clique, by descending total value.
fn seed_edges<'g>(
    env: &separate::SeparationEnv<'_>,
    graph: &graph::ConflictAdj,
    candidates: &[Candidate<'g>],
    work: &mut u64,
) -> Vec<SeedEdge<'g>> {
    let by_lit: BTreeMap<structure::BinaryLiteral, Candidate<'g>> =
        candidates.iter().map(|&cand| (cand.lit, cand)).collect();
    let mut seen: BTreeSet<(structure::BinaryLiteral, structure::BinaryLiteral)> = BTreeSet::new();
    let mut seeds = Vec::new();
    'scan: for &first in candidates {
        for &clique_idx in first.cliques {
            if env.must_stop(*work) {
                break 'scan;
            }
            let Some(clique) = graph.cliques.get(clique_idx as usize) else {
                continue;
            };
            let Some(scope) = env.join_scope(clique.validity) else {
                continue;
            };
            for (idx, &lit) in clique.members.iter().enumerate() {
                if idx.is_multiple_of(4) {
                    *work = work.saturating_add(1);
                    if env.must_stop(*work) {
                        break 'scan;
                    }
                }
                if lit <= first.lit || lit.column == first.lit.column {
                    continue;
                }
                if let Some(&second) = by_lit.get(&lit)
                    && seen.insert((first.lit, lit))
                {
                    seeds.push(SeedEdge {
                        weight: first.value + second.value,
                        ends: [first, second],
                        scope,
                    });
                }
            }
        }
    }
    seeds.sort_by(|l, r| {
        r.weight
            .total_cmp(&l.weight)
            .then_with(|| l.ends.map(|end| end.lit).cmp(&r.ends.map(|end| end.lit)))
    });

    seeds
}

/// Greedily grows maximal cliques from the highest fractional literal pairs via clique incidence.
fn separate_lifted(
    graph: &graph::ConflictAdj,
    candidates: &[Candidate<'_>],
    sink: &mut emit::CutSink<'_>,
    work: &mut u64,
) {
    let env = sink.env;
    for seed in seed_edges(env, graph, candidates, work) {
        if env.must_stop(*work) {
            break;
        }
        let (mut members, scope, sum) = grow_clique(env, graph, candidates, &seed, work);
        if members.len() >= 3 && sum > 1.0 + sink.min_violation {
            members.sort();
            sink.emit_lifted(graph, members, scope);
        }
    }
}

/// Adds candidates in order while they conflict with every member, returning the clique with its
/// validity and total value.
fn grow_clique(
    env: &separate::SeparationEnv<'_>,
    graph: &graph::ConflictAdj,
    candidates: &[Candidate<'_>],
    seed: &SeedEdge<'_>,
    work: &mut u64,
) -> (Vec<structure::BinaryLiteral>, validity::Validity, f64) {
    let mut members = seed.ends.to_vec();
    let mut scope = seed.scope;
    let mut sum = seed.weight;
    for &cand in candidates {
        if env.must_stop(*work) {
            break;
        }
        if seed.ends.iter().any(|end| end.lit == cand.lit) {
            continue;
        }
        *work = work.saturating_add(util::sat_u64(members.len()));
        let joined = members.iter().try_fold(scope, |scope, member| {
            if member.lit.column == cand.lit.column {
                return None;
            }
            let edge = graph.edge_between_slices(member.cliques, cand.cliques)?;
            separate::join_validity(scope, edge.validity, env.scope.lineage)
        });
        if let Some(joined) = joined {
            members.push(cand);
            scope = joined;
            sum += cand.value;
        }
    }

    (
        members.into_iter().map(|member| member.lit).collect(),
        scope,
        sum,
    )
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::space::{node as space_node, validity};
    use milp_model::kernel::cut_proof as cp;
    use milp_model::kernel::structure;

    use crate::env as separate;
    use crate::exact;
    use crate::families::clique;

    #[test]
    fn clique_pass1_joins_node_validity_and_records_local_binary_premises() {
        let mut pb = builder::Builder::new();
        let x0 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        let x2 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        let r0 = pb
            .add_linear_domain(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();

        let mut stores = structure::Structure::new();
        let l0 = structure::BinaryLiteral::new(x0, structure::BinaryPolarity::One);
        let l1 = structure::BinaryLiteral::new(x1, structure::BinaryPolarity::One);
        let l2 = structure::BinaryLiteral::new(x2, structure::BinaryPolarity::One);
        stores.cliques.insert(structure::CliqueRecord {
            members: vec![l0, l1, l2],
            sense: structure::CliqueSense::AtMostOne,
            support: Some(r0),
            validity: prob.validity(),
        });

        let bin_bounds = domain::Bounds::new(0, 1).unwrap();
        let side = exact::BoundSides::new(
            bin_bounds,
            exact::SideAuthority::Exact,
            exact::SideAuthority::Exact,
        );
        let col_sides = vec![side, side, side];
        let row_bounds = domain::Bounds::new(-domain::BOUND_LIMIT, 1).unwrap();
        let rside = exact::BoundSides::new(
            row_bounds,
            exact::SideAuthority::Steering,
            exact::SideAuthority::Exact,
        );
        let row_sides = vec![rside];
        let point = [0.5_f64, 0.4_f64, 0.3_f64];

        let node_scope = validity::Validity::below(space_node::NodeId::new(0, 4));
        let root_lin = space_node::Lineage::root(space_node::NodeId::new(0, 0));
        let lin = space_node::Lineage::below(&root_lin, space_node::NodeId::new(0, 4));
        let mut scope = separate::SeparationScope::root(node_scope, lvl);
        scope.lineage = Some(&lin);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            scope,
        );

        let res = clique::separate(&env, separate::BaseSlices::default());
        assert_eq!(res.cuts.len(), 1);
        let c = res.cuts.first().expect("clique cut");
        assert_eq!(c.proof().validity(), node_scope);
        let comb = c.proof().as_combined().expect("combined proof");
        assert!(
            comb.rows.iter().any(|(p, _)| matches!(
                p,
                cp::RowPremise::Problem { constraint: cid, .. } if *cid == r0
            )),
            "Pass 1 clique cut must record support row premise r0: {:?}",
            comb.rows
        );
        for col in [x0, x1, x2] {
            assert!(
                comb.columns
                    .iter()
                    .any(|(p, _)| p.column == col && p.side == domain::Side::Upper && p.value == 1),
                "expected local binary Upper(1) premise on {col:?}: {:?}",
                comb.columns
            );
        }
    }

    /// Separates `leaves` stored edges `x + (1 - y) <= 1` sharing one hub `y`, plus one stored
    /// triangle, and returns the `(support, violation)` of each emitted cut.
    fn separate_hub_edges(leaves: usize) -> Vec<(usize, f64)> {
        let mut pb = builder::Builder::new();
        let hub = pb.add_binary().unwrap();
        let xs: Vec<column::Id> = (0..leaves).map(|_| pb.add_binary().unwrap()).collect();
        let tri: Vec<column::Id> = (0..3).map(|_| pb.add_binary().unwrap()).collect();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(hub, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();

        let one = |col| structure::BinaryLiteral::new(col, structure::BinaryPolarity::One);
        let mut stores = structure::Structure::new();
        let mut insert = |members| {
            stores.cliques.insert(structure::CliqueRecord {
                members,
                sense: structure::CliqueSense::AtMostOne,
                support: None,
                validity: prob.validity(),
            });
        };
        for &x in &xs {
            insert(vec![one(x), one(hub).negated()]);
        }
        insert(tri.iter().map(|&col| one(col)).collect());

        // Violations rise with the leaf index, so index order is the reverse of the ranking.
        let mut point = vec![0.0_f64];
        point.extend((1..=leaves).map(|i| 0.2 + 0.5 * (i as f64) / (leaves as f64)));
        point.extend([0.5_f64; 3]);
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        );

        clique::separate(&env, separate::BaseSlices::default())
            .cuts
            .iter()
            .map(|c| (c.support(), c.activity(&point) - (c.upper() as f64)))
            .collect()
    }

    #[test]
    fn clique_caps_edge_cuts_at_the_most_violated_and_keeps_larger_cliques() {
        let leaves = 3 * super::MAX_EDGE_CUTS;
        let found = separate_hub_edges(leaves);
        let edges: Vec<f64> = found.iter().filter(|c| c.0 == 2).map(|c| c.1).collect();

        assert_eq!(edges.len(), super::MAX_EDGE_CUTS);
        assert_eq!(found.iter().filter(|c| c.0 == 3).count(), 1);
        assert!(edges.is_sorted_by(|l, r| l >= r));
        let weakest_kept =
            0.2 + 0.5 * ((leaves - super::MAX_EDGE_CUTS + 1) as f64) / (leaves as f64);
        assert!(edges.iter().all(|&v| v >= weakest_kept - 1e-9));
    }

    #[test]
    fn clique_emits_every_violated_edge_below_the_cap() {
        let found = separate_hub_edges(super::MAX_EDGE_CUTS - 1);

        assert_eq!(
            found.iter().filter(|c| c.0 == 2).count(),
            super::MAX_EDGE_CUTS - 1
        );
    }

    #[test]
    fn clique_odd_cycle_records_cycle_row_premises_and_node_validity() {
        let mut pb = builder::Builder::new();
        let vars: Vec<column::Id> = (0..5)
            .map(|_| {
                pb.add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
                    .unwrap()
            })
            .collect();
        let mut rows = Vec::new();
        for i in 0..5 {
            let u = *vars.get(i).unwrap();
            let v = *vars.get((i + 1) % 5).unwrap();
            let r = pb
                .add_linear_domain(
                    vec![(u, 1), (v, 1)],
                    domain::Range::AtMost(1),
                    constraint::Origin::Model(constraint::Tag::new(u32::try_from(i).unwrap())),
                )
                .unwrap();
            rows.push(r);
        }
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(*vars.first().unwrap(), 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();

        let mut stores = structure::Structure::new();
        for (i, &r) in rows.iter().enumerate() {
            let u = *vars.get(i).unwrap();
            let v = *vars.get((i + 1) % 5).unwrap();
            let lu = structure::BinaryLiteral::new(u, structure::BinaryPolarity::One);
            let lv = structure::BinaryLiteral::new(v, structure::BinaryPolarity::One);
            stores.cliques.insert(structure::CliqueRecord {
                members: vec![lu, lv],
                sense: structure::CliqueSense::AtMostOne,
                support: Some(r),
                validity: prob.validity(),
            });
        }

        let bin_bounds = domain::Bounds::new(0, 1).unwrap();
        let side = exact::BoundSides::new(
            bin_bounds,
            exact::SideAuthority::Exact,
            exact::SideAuthority::Exact,
        );
        let col_sides = vec![side; 5];
        let row_bounds = domain::Bounds::new(-domain::BOUND_LIMIT, 1).unwrap();
        let rside = exact::BoundSides::new(
            row_bounds,
            exact::SideAuthority::Steering,
            exact::SideAuthority::Exact,
        );
        let row_sides = vec![rside; 5];
        let point = [0.45_f64; 5];

        let node_scope = validity::Validity::below(space_node::NodeId::new(0, 5));
        let root_lin = space_node::Lineage::root(space_node::NodeId::new(0, 0));
        let lin = space_node::Lineage::below(&root_lin, space_node::NodeId::new(0, 5));
        let mut scope = separate::SeparationScope::root(node_scope, lvl);
        scope.lineage = Some(&lin);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            scope,
        );

        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let res = clique::separate(&env, separate::BaseSlices::new(&bases));
        let odd_cut = res
            .cuts
            .iter()
            .find(|c| {
                c.proof()
                    .as_combined()
                    .is_some_and(|comb| comb.divisor == 2 && c.terms().len() == 5)
            })
            .expect("expected violated 5-cycle odd-cycle cut");
        assert_eq!(odd_cut.proof().validity(), node_scope);
        let comb = odd_cut.proof().as_combined().expect("combined proof");
        for &expected_row in &rows {
            assert!(
                comb.rows.iter().any(|(p, _)| matches!(
                    p,
                    cp::RowPremise::Problem { constraint: cid, .. } if *cid == expected_row
                )),
                "odd-cycle cut must include edge row premise {expected_row:?}: {:?}",
                comb.rows
            );
        }
    }

    #[test]
    fn clique_greedy_lifting_emits_arbitrary_k_clique_above_three() {
        let mut pb = builder::Builder::new();
        let vars: Vec<column::Id> = (0..4).map(|_| pb.add_binary().unwrap()).collect();
        let mut tag = 0_u32;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let u = *vars.get(i).unwrap();
                let v = *vars.get(j).unwrap();
                pb.add_linear_domain(
                    vec![(u, 1), (v, 1)],
                    domain::Range::AtMost(1),
                    constraint::Origin::Model(constraint::Tag::new(tag)),
                )
                .unwrap();
                tag = tag.saturating_add(1);
            }
        }
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(*vars.first().unwrap(), 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let stores = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.45_f64; 4];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        );
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let res = clique::separate(&env, separate::BaseSlices::new(&bases));
        assert!(
            res.cuts
                .iter()
                .any(|c| c.terms().len() == 4 && c.upper() == 1),
            "expected full 4-literal lifted clique cut, got {:?}",
            res.cuts
        );
    }

    #[test]
    fn clique_skips_unsupported_probe_implications_and_preserves_pass2_budget() {
        use milp_model::kernel::trail;

        use crate::settings;

        let mut pb = builder::Builder::new();
        let vars: Vec<column::Id> = (0..4).map(|_| pb.add_binary().unwrap()).collect();
        let extra: Vec<column::Id> = (0..40).map(|_| pb.add_binary().unwrap()).collect();
        let mut tag = 0_u32;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let u = *vars.get(i).unwrap();
                let v = *vars.get(j).unwrap();
                pb.add_linear_domain(
                    vec![(u, 1), (v, 1)],
                    domain::Range::AtMost(1),
                    constraint::Origin::Model(constraint::Tag::new(tag)),
                )
                .unwrap();
                tag = tag.saturating_add(1);
            }
        }
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(*vars.first().unwrap(), 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let mut stores = structure::Structure::new();
        // Insert hundreds of unsupported probing observations that would otherwise exhaust a tight budget.
        for (i, &u) in extra.iter().enumerate() {
            for &v in extra.iter().skip(i + 1) {
                stores.implications.insert(structure::ImplicationEdge {
                    trigger: trail::Literal::new(u, domain::Side::Lower, 1),
                    implied: trail::Literal::new(v, domain::Side::Upper, 0),
                    support: None,
                    validity: prob.validity(),
                });
            }
        }
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let mut point = vec![0.45_f64; 4];
        point.extend(vec![0.0_f64; extra.len()]);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        )
        .with_control(separate::PassControl::new(
            settings::CutSettings::default(),
            128,
            None,
        ));
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let res = clique::separate(&env, separate::BaseSlices::new(&bases));
        assert!(
            res.cuts
                .iter()
                .any(|c| c.terms().len() == 4 && c.upper() == 1),
            "expected Pass 2 lifted 4-clique cut despite probing implications, got {:?}",
            res.cuts
        );
    }

    #[test]
    fn clique_indexes_large_cliques_above_64_without_pairwise_cliff() {
        let mut pb = builder::Builder::new();
        let vars: Vec<column::Id> = (0..80).map(|_| pb.add_binary().unwrap()).collect();
        let r0 = pb
            .add_linear_domain(
                vars.iter().map(|&c| (c, 1)).collect(),
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(*vars.first().unwrap(), 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let mut stores = structure::Structure::new();
        stores.cliques.insert(structure::CliqueRecord {
            members: vars
                .iter()
                .map(|&c| structure::BinaryLiteral::new(c, structure::BinaryPolarity::One))
                .collect(),
            sense: structure::CliqueSense::AtMostOne,
            support: Some(r0),
            validity: prob.validity(),
        });
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = vec![0.05_f64; 80];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        );
        let res = clique::separate(&env, separate::BaseSlices::default());
        assert!(
            res.cuts
                .iter()
                .any(|c| c.terms().len() == 80 && c.upper() == 1),
            "expected 80-member clique cut via O(|C|) incidence indexing"
        );
    }

    #[test]
    fn clique_strips_fixed_binaries_across_all_signs_and_values() {
        // Test all 4 (v, coeff_sign) cases on a fixed column x_f alongside unfixed binaries x0, x1:
        // Case A: v = 0, coeff = +3 -> 3*x_f + x0 + x1 <= 1 (needs Lower(0) wt 3 -> global)
        // Case B: v = 0, coeff = -3 -> -3*x_f + x0 + x1 <= 1 (needs Upper(0) wt 3 -> local)
        // Case C: v = 1, coeff = +3 -> 3*x_f + x0 + x1 <= 4 (needs Lower(1) wt 3 -> local)
        // Case D: v = 1, coeff = -3 -> -3*x_f + x0 + x1 <= -2 (needs Upper(1) wt 3 -> global)
        let cases = [
            (0_i64, 3_i64, 1_i64, domain::Side::Lower),
            (0_i64, -3_i64, 1_i64, domain::Side::Upper),
            (1_i64, 3_i64, 4_i64, domain::Side::Lower),
            (1_i64, -3_i64, -2_i64, domain::Side::Upper),
        ];

        let bin_bounds = domain::Bounds::new(0, 1).unwrap();
        let bin_side = exact::BoundSides::new(
            bin_bounds,
            exact::SideAuthority::Exact,
            exact::SideAuthority::Exact,
        );
        let node_scope = validity::Validity::below(space_node::NodeId::new(0, 4));
        let root_lin = space_node::Lineage::root(space_node::NodeId::new(0, 0));
        let lin = space_node::Lineage::below(&root_lin, space_node::NodeId::new(0, 4));

        for (fix_val, fix_coeff, rhs, expected_side) in cases {
            let mut pb = builder::Builder::new();
            let xf = pb.add_binary().unwrap();
            let x0 = pb.add_binary().unwrap();
            let x1 = pb.add_binary().unwrap();
            pb.add_linear_domain(
                vec![(xf, fix_coeff), (x0, 1), (x1, 1)],
                domain::Range::AtMost(rhs),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            let lvl = pb
                .add_level(
                    objective::Sense::Minimize,
                    [(x0, 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
            let prob = pb.build().unwrap();
            let stores = structure::Structure::new();

            let fix_bounds = domain::Bounds::new(fix_val, fix_val).unwrap();
            let fix_side = exact::BoundSides::new(
                fix_bounds,
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            );
            let col_sides = vec![fix_side, bin_side, bin_side];
            let row_sides = exact::read_row_bound_sides(&prob);
            let point = [fix_val as f64, 0.7_f64, 0.7_f64];
            let scope = separate::SeparationScope::root(node_scope, lvl).with_lineage(Some(&lin));
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &stores),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                scope,
            );
            let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
            let res = clique::separate(&env, separate::BaseSlices::new(&bases));
            assert_eq!(
                res.cuts.len(),
                1,
                "expected 1 packing cut for (v={fix_val}, c={fix_coeff})"
            );
            let c = res.cuts.first().unwrap();
            assert_eq!(c.terms(), &[(x0, 1), (x1, 1)]);
            assert_eq!(c.upper(), 1);
            assert_eq!(c.validity(), node_scope);
            let comb = c.proof().as_combined().unwrap();
            assert_eq!(comb.divisor, 1);
            assert!(
                comb.columns.iter().any(|&(p, w)| {
                    p.column == xf && p.side == expected_side && p.value == fix_val && w == 3
                }),
                "missing expected premise ({expected_side:?}, {fix_val}, 3) in {:?}",
                comb.columns
            );
        }
    }

    #[test]
    fn clique_extracts_weighted_and_equal_coeff_packings_across_k_2_3_4() {
        for k in 2_usize..=4 {
            // Equal-coeff rounded packing: 2 * sum x_j <= 3 (K = 2, 3, 4) -> sum x_j <= 1.
            let mut pb_eq = builder::Builder::new();
            let vars_eq: Vec<column::Id> = (0..k).map(|_| pb_eq.add_binary().unwrap()).collect();
            pb_eq
                .add_linear_domain(
                    vars_eq.iter().map(|&c| (c, 2)).collect(),
                    domain::Range::AtMost(3),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .unwrap();
            let lvl_eq = pb_eq
                .add_level(
                    objective::Sense::Minimize,
                    [(*vars_eq.first().unwrap(), 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
            let prob_eq = pb_eq.build().unwrap();
            let stores_eq = structure::Structure::new();
            let col_sides_eq = exact::read_col_bound_sides(&prob_eq);
            let row_sides_eq = exact::read_row_bound_sides(&prob_eq);
            let point_eq = vec![0.7_f64; k];
            let env_eq = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob_eq, &stores_eq),
                separate::RelaxationState::new(&col_sides_eq, &row_sides_eq, &point_eq),
                separate::SeparationScope::root(prob_eq.validity(), lvl_eq),
            );
            let bases_eq =
                separate::collect_base_inequalities(&prob_eq, &row_sides_eq, prob_eq.validity());
            let res_eq = clique::separate(&env_eq, separate::BaseSlices::new(&bases_eq));
            let eq_cut = res_eq
                .cuts
                .iter()
                .find(|c| c.terms().len() == k && c.upper() == 1)
                .expect("expected equal-coeff rounded packing cut");
            assert_eq!(eq_cut.proof().as_combined().unwrap().divisor, 2);

            // Unequal-weight packing with negative term:
            // 3*x0 - 4*x1 + 5*x2 + ... <= 1 (normalized: 3*x0 + 4*(1-x1) + 5*x2 + ... <= 5, min_w=3, 3 <= 5 < 6)
            // -> x0 + (1 - x1) + x2 + ... <= 1 => x0 - x1 + x2 + ... <= 0.
            let mut pb_wt = builder::Builder::new();
            let vars_wt: Vec<column::Id> = (0..k).map(|_| pb_wt.add_binary().unwrap()).collect();
            let mut row_terms = Vec::with_capacity(k);
            let mut pt_wt = Vec::with_capacity(k);
            for (idx, &col) in vars_wt.iter().enumerate() {
                let mag = i64::try_from(idx + 3).unwrap();
                if idx == 1 {
                    row_terms.push((col, -mag));
                    pt_wt.push(0.2_f64);
                } else {
                    row_terms.push((col, mag));
                    pt_wt.push(0.8_f64);
                }
            }
            pb_wt
                .add_linear_domain(
                    row_terms,
                    domain::Range::AtMost(1),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .unwrap();
            let lvl_wt = pb_wt
                .add_level(
                    objective::Sense::Minimize,
                    [(*vars_wt.first().unwrap(), 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
            let prob_wt = pb_wt.build().unwrap();
            let stores_wt = structure::Structure::new();
            let col_sides_wt = exact::read_col_bound_sides(&prob_wt);
            let row_sides_wt = exact::read_row_bound_sides(&prob_wt);
            let env_wt = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob_wt, &stores_wt),
                separate::RelaxationState::new(&col_sides_wt, &row_sides_wt, &pt_wt),
                separate::SeparationScope::root(prob_wt.validity(), lvl_wt),
            );
            let bases_wt =
                separate::collect_base_inequalities(&prob_wt, &row_sides_wt, prob_wt.validity());
            let res_wt = clique::separate(&env_wt, separate::BaseSlices::new(&bases_wt));
            let wt_cut = res_wt
                .cuts
                .iter()
                .find(|c| c.terms().len() == k && c.upper() == 0)
                .expect("expected weighted complemented packing cut");
            assert_eq!(wt_cut.proof().as_combined().unwrap().divisor, 3);
        }

        // Rejection check: rhs == 2 * min_w (2*x0 + 3*x1 <= 4) is not a valid clique (x0=1, x1=0.. wait 2*x0+2*x1<=4 is feasible at (1,1)).
        let mut pb_rej = builder::Builder::new();
        let x0 = pb_rej.add_binary().unwrap();
        let x1 = pb_rej.add_binary().unwrap();
        pb_rej
            .add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtMost(4),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let lvl_rej = pb_rej
            .add_level(
                objective::Sense::Minimize,
                [(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob_rej = pb_rej.build().unwrap();
        let stores_rej = structure::Structure::new();
        let col_sides_rej = exact::read_col_bound_sides(&prob_rej);
        let row_sides_rej = exact::read_row_bound_sides(&prob_rej);
        let pt_rej = [0.9_f64, 0.9_f64];
        let env_rej = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob_rej, &stores_rej),
            separate::RelaxationState::new(&col_sides_rej, &row_sides_rej, &pt_rej),
            separate::SeparationScope::root(prob_rej.validity(), lvl_rej),
        );
        let bases_rej =
            separate::collect_base_inequalities(&prob_rej, &row_sides_rej, prob_rej.validity());
        let res_rej = clique::separate(&env_rej, separate::BaseSlices::new(&bases_rej));
        assert!(res_rej.cuts.is_empty());
    }
}
