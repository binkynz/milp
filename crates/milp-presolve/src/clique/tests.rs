use std::collections::BTreeMap;

use proptest::prelude::*;

use milp_core::{clock, domain, problem, space};
use milp_model::ablation;
use milp_model::kernel;
use milp_model::policy;

use super::super::clique;
use super::super::record;
use super::super::working;
use super::coeff;
use super::cover;
use super::fix;
use super::scc;
use super::tighten;

fn test_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
}

fn plain_cover_index(cliques: &kernel::structure::CliqueTable) -> clique::cover_index::CoverIndex {
    let mut out = clique::cover_index::CoverIndex::default();
    for (c_idx, rec) in cliques.records().iter().enumerate() {
        out.register(c_idx, &rec.members, None);
    }
    out
}

#[test]
fn rows_cannot_drop_each_others_side_through_their_own_cliques_across_ladder() {
    // Row A covers `0..k`, row B covers `1..=k`, both `== 1`. A clique supported by B spans
    // A's columns and one supported by A spans B's, so either `<= 1` side is implied by the
    // other row, but dropping both admits `x_0 = x_k = 1`.
    for k in [2_u32, 3, 8, 31] {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let xs: Vec<_> = (0..=k).map(|_| b.add_binary().unwrap()).collect();
        let row_a: Vec<_> = xs.iter().take(k as usize).map(|&c| (c, 1)).collect();
        let row_b: Vec<_> = xs.iter().skip(1).map(|&c| (c, 1)).collect();
        b.add_linear_domain(row_a, domain::Range::Equal(1), tag)
            .unwrap();
        b.add_linear_domain(row_b, domain::Range::Equal(1), tag)
            .unwrap();
        b.objective(xs.iter().map(|&c| (c, 1)).collect()).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let members: Vec<_> = xs
            .iter()
            .map(|&column| kernel::structure::BinaryLiteral {
                column,
                polarity: kernel::structure::BinaryPolarity::One,
            })
            .collect();
        let mut cliques = kernel::structure::CliqueTable::new();
        for support in [1_u32, 0] {
            cliques.insert(kernel::structure::CliqueRecord {
                members: members.clone(),
                sense: kernel::structure::CliqueSense::AtMostOne,
                support: Some(problem::constraint::Id::new(support)),
                validity: kernel::structure::global_validity(),
            });
        }
        let _ = clique::tighten::tighten_with_cliques(
            &mut ws,
            &cliques,
            space::Acceptance::Every,
            false,
            None,
            &mut clk,
        )
        .unwrap();

        let uppers = ws
            .form
            .rows
            .iter()
            .filter(|r| r.live && r.upper == Some(1))
            .count();
        assert!(uppers >= 1, "k={k}: both rows lost their <= 1 side");
        assert!(
            ws.form.rows.iter().all(|r| r.live && r.lower == Some(1)),
            "k={k}: lower sides must stay"
        );
    }
}

#[test]
fn proper_subset_at_most_one_row_is_subsumed_and_retired() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_integer(0, 1).unwrap();
    let x1 = b.add_integer(0, 1).unwrap();
    let x2 = b.add_integer(0, 1).unwrap();
    let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::AtMost(1),
        tag,
    )
    .unwrap();
    b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtMost(1), tag)
        .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();

    assert!(analysis.modified);
    assert_eq!(analysis.cliques.records().len(), 1);
    assert_eq!(
        analysis.cliques.records().first().map(|r| r.members.len()),
        Some(3)
    );
    assert!(ws.form.rows.first().is_some_and(|r| r.live));
    assert!(ws.form.rows.get(1).is_some_and(|r| !r.live));
}

#[test]
fn mixed_polarity_clique_tightens_both_clique_and_non_clique_columns() {
    // Mixed-polarity clique: x0 + (1 - x1) <= 1 (i.e. x0 - x1 <= 0).
    // Row: 5 x0 - 3 x1 + 4 x2 >= 5, with all binaries.
    // Without clique awareness, max(5 x0 - 3 x1) = 5 so x2 stays [0, 1].
    // With clique awareness, max(5 x0 - 3 x1) = 2 so 4 x2 >= 3 forces x2 = 1.
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_integer(0, 1).unwrap();
    let x1 = b.add_integer(0, 1).unwrap();
    let x2 = b.add_integer(0, 1).unwrap();
    let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    b.add_linear_domain(vec![(x0, 1), (x1, -1)], domain::Range::AtMost(0), tag)
        .unwrap();
    b.add_linear_domain(
        vec![(x0, 5), (x1, -3), (x2, 4)],
        domain::Range::AtLeast(5),
        tag,
    )
    .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x2, 1)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();

    assert!(analysis.modified);
    assert_eq!(
        ws.cols.boxes.get(x2.slot()).copied(),
        Some(domain::Bounds::new(1, 1).unwrap())
    );

    // ExactlyOne clique: y0 + y1 == 1, row: -4 y0 + 8 y1 <= 4.
    // Naive least without y1 is -4 so y1 <= 1; with ExactlyOne, y1 = 1 forces y0 = 0
    // giving activity 8 > 4, so y1 must be fixed to 0.
    let mut b2 = problem::builder::Builder::new();
    let y0 = b2.add_integer(0, 1).unwrap();
    let y1 = b2.add_integer(0, 1).unwrap();
    b2.add_linear_domain(vec![(y0, 1), (y1, 1)], domain::Range::Equal(1), tag)
        .unwrap();
    b2.add_linear_domain(vec![(y0, -4), (y1, 8)], domain::Range::AtMost(4), tag)
        .unwrap();
    b2.add_level(
        problem::objective::Sense::Minimize,
        vec![(y0, 1)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let prob2 = b2.build().unwrap();

    let mut clk2 = test_clock();
    let mut ws2 = working::Working::from_problem(&prob2, None, &mut clk2).unwrap();
    let analysis2 = clique::run(&mut ws2, space::Acceptance::Every, None, &mut clk2).unwrap();

    assert!(analysis2.modified);
    assert_eq!(
        ws2.cols.boxes.get(y1.slot()).copied(),
        Some(domain::Bounds::new(0, 0).unwrap())
    );
}

#[test]
fn lower_and_mixed_cliques_two_var_implications_and_coeff_tightening() {
    let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();
    let x3 = b.add_binary().unwrap();
    let w = b.add_integer(1, 4).unwrap();
    let c = b.add_integer(0, 50).unwrap();

    // Lower-side unit clique: x0 + x1 >= 1 => AtMostOne({x0=0, x1=0}).
    b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtLeast(1), tag)
        .unwrap();
    // Mixed binary+bounded lower clique: 4*x2 + 4*x3 - w >= 2 (w in [1, 4], max_nonbin = -1):
    // negated: -4*x2 - 4*x3 + w <= -2 => (1-x2) + (1-x3) -> 4*(1-x2) + 4*(1-x3) <= 5 (norm_rhs=5, half=2).
    b.add_linear_domain(
        vec![(x2, 4), (x3, 4), (w, -1)],
        domain::Range::AtLeast(2),
        tag,
    )
    .unwrap();
    // 2-var VUB row: c - 20*x0 <= 5 => x0 == 1 => c <= 25, x0 == 0 => c <= 5.
    b.add_linear_domain(vec![(c, 1), (x0, -20)], domain::Range::AtMost(5), tag)
        .unwrap();
    // Row whose coefficients tighten only with clique span:
    // AtMostOne({x0=0, x1=0}) forces 3*x0 + 3*x1 >= 3, so pinning x2 = 1 gives
    // min(5*1 + 3*x0 + 3*x1) = 8 > 4 (m_slack = 8, d = 4) => tightens coeff of x2 from 5 to 1!
    b.add_linear_domain(
        vec![(x2, 5), (x0, 3), (x1, 3)],
        domain::Range::AtLeast(4),
        tag,
    )
    .unwrap();
    b.objective(vec![(x0, 1), (x1, 1), (x2, 1), (c, 1)])
        .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();

    assert!(analysis.cliques.records().iter().any(|cl| {
        cl.members
            .contains(&milp_model::kernel::structure::BinaryLiteral::new(
                x0,
                milp_model::kernel::structure::BinaryPolarity::Zero,
            ))
            && cl
                .members
                .contains(&milp_model::kernel::structure::BinaryLiteral::new(
                    x1,
                    milp_model::kernel::structure::BinaryPolarity::Zero,
                ))
    }));
    assert!(analysis.cliques.records().iter().any(|cl| {
        cl.members
            .contains(&milp_model::kernel::structure::BinaryLiteral::new(
                x2,
                milp_model::kernel::structure::BinaryPolarity::Zero,
            ))
            && cl
                .members
                .contains(&milp_model::kernel::structure::BinaryLiteral::new(
                    x3,
                    milp_model::kernel::structure::BinaryPolarity::Zero,
                ))
    }));
    assert!(analysis.implications.edges().iter().any(|e| {
        e.trigger == milp_model::kernel::trail::Literal::upper(x0, 0)
            && e.implied == milp_model::kernel::trail::Literal::upper(c, 5)
    }));
    assert!(ws.log.counts.coeffs_tightened >= 1);
}

#[test]
fn star_clique_extraction_recovers_primary_and_star_cliques_for_both_row_senses() {
    let mut b = problem::builder::Builder::new();
    let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();
    let x3 = b.add_binary().unwrap();
    let y0 = b.add_binary().unwrap();
    let y1 = b.add_binary().unwrap();
    let y2 = b.add_binary().unwrap();
    let y3 = b.add_binary().unwrap();
    // 8*x0 + 7*x1 + 4*x2 + 3*x3 <= 10 -> primary {x0=1, x1=1, x2=1}, star {x0=1, x3=1}.
    b.add_linear_domain(
        vec![(x0, 8), (x1, 7), (x2, 4), (x3, 3)],
        domain::Range::AtMost(10),
        tag,
    )
    .unwrap();
    // 8*y0 + 7*y1 + 4*y2 + 3*y3 >= 12 -> primary {y0=0, y1=0, y2=0}, star {y0=0, y3=0}.
    b.add_linear_domain(
        vec![(y0, 8), (y1, 7), (y2, 4), (y3, 3)],
        domain::Range::AtLeast(12),
        tag,
    )
    .unwrap();
    b.objective(vec![
        (x0, 1),
        (x1, 1),
        (x2, 1),
        (x3, 1),
        (y0, 1),
        (y1, 1),
        (y2, 1),
        (y3, 1),
    ])
    .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();

    let lit_one = |c| {
        milp_model::kernel::structure::BinaryLiteral::new(
            c,
            milp_model::kernel::structure::BinaryPolarity::One,
        )
    };
    let lit_zero = |c| {
        milp_model::kernel::structure::BinaryLiteral::new(
            c,
            milp_model::kernel::structure::BinaryPolarity::Zero,
        )
    };
    assert!(
        analysis
            .cliques
            .records()
            .iter()
            .any(|cl| cl.members == vec![lit_one(x0), lit_one(x1), lit_one(x2)])
    );
    assert!(
        analysis
            .cliques
            .records()
            .iter()
            .any(|cl| cl.members == vec![lit_one(x0), lit_one(x3)])
    );
    assert!(
        analysis
            .cliques
            .records()
            .iter()
            .any(|cl| cl.members == vec![lit_zero(y0), lit_zero(y1), lit_zero(y2)])
    );
    assert!(
        analysis
            .cliques
            .records()
            .iter()
            .any(|cl| cl.members == vec![lit_zero(y0), lit_zero(y3)])
    );
}

#[test]
fn extract_gub_links_recovers_epigraph_and_weighted_binary_gubs() {
    let mut b = problem::builder::Builder::new();
    let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    let b0 = b.add_binary().unwrap();
    let b1 = b.add_binary().unwrap();
    let b2 = b.add_binary().unwrap();
    let y_assign = b.add_binary().unwrap();
    let z_epi = b.add_continuous(0, 1_000).unwrap();

    b.add_linear_domain(
        vec![(b0, 1), (b1, 1), (b2, 1)],
        domain::Range::Equal(1),
        tag,
    )
    .unwrap();
    b.add_linear_domain(
        vec![(z_epi, 1), (b0, -12), (b1, -18)],
        domain::Range::AtLeast(0),
        tag,
    )
    .unwrap();
    b.add_linear_domain(
        vec![(y_assign, 4), (b0, -4), (b1, -2)],
        domain::Range::AtMost(0),
        tag,
    )
    .unwrap();
    b.objective(vec![(z_epi, 1), (y_assign, 1)]).unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let mut analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();
    clique::link_gubs(&mut ws, &mut analysis, None, &mut clk).unwrap();

    assert!(analysis.gubs.links().iter().any(|g| g.target == z_epi));
    assert!(analysis.gubs.links().iter().any(|g| g.target == y_assign));
}

#[test]
fn gub_links_fix_targets_beyond_the_plain_row_span_across_ladder() {
    // Block j: `sum_i y_ji <= 1` (the clique) and `sum_i y_ji - 2 x_j >= 0`. The plain span
    // of the second row allows `x_j = 1`; its GUB link caps the clique part at 1, so x_j = 0.
    for blocks in [1_u32, 2, 3] {
        for m in [2_u32, 3, 8, 31] {
            let mut b = problem::builder::Builder::new();
            let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
            let mut cliques = kernel::structure::CliqueTable::new();
            let mut targets = Vec::new();
            let mut members_all = Vec::new();
            for j in 0..blocks {
                let ys: Vec<_> = (0..m).map(|_| b.add_binary().unwrap()).collect();
                let x = b.add_binary().unwrap();
                b.add_linear_domain(
                    ys.iter().map(|&c| (c, 1)).collect(),
                    domain::Range::AtMost(1),
                    tag,
                )
                .unwrap();
                let mut gub_row: Vec<_> = ys.iter().map(|&c| (c, 1)).collect();
                gub_row.push((x, -2));
                b.add_linear_domain(gub_row, domain::Range::AtLeast(0), tag)
                    .unwrap();
                let members: Vec<_> = ys
                    .iter()
                    .map(|&column| kernel::structure::BinaryLiteral {
                        column,
                        polarity: kernel::structure::BinaryPolarity::One,
                    })
                    .collect();
                cliques.insert(kernel::structure::CliqueRecord {
                    members,
                    sense: kernel::structure::CliqueSense::AtMostOne,
                    support: Some(problem::constraint::Id::new(2 * j)),
                    validity: kernel::structure::global_validity(),
                });
                targets.push(x);
                members_all.extend(ys);
            }
            b.objective(targets.iter().map(|&c| (c, -1)).collect())
                .unwrap();
            let prob = b.build().unwrap();

            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
            let mut gubs = kernel::structure::GubTable::new();
            clique::extract_gub_links(
                &ws,
                &cliques,
                &plain_cover_index(&cliques),
                &mut gubs,
                kernel::structure::global_validity(),
                None,
                &mut clk,
            );
            assert_eq!(gubs.links().len(), blocks as usize, "blocks={blocks} m={m}");

            let before = clk.spent_sub_ticks();
            assert!(
                clique::tighten::tighten_with_gub_links(&mut ws, &cliques, &gubs, None, &mut clk)
                    .unwrap()
            );
            let charged = clk.spent_sub_ticks().saturating_sub(before);
            for &x in &targets {
                assert_eq!(ws.fixed_value(x.get()), Some(0), "blocks={blocks} m={m}");
            }
            assert!(
                members_all
                    .iter()
                    .all(|y| ws.fixed_value(y.get()).is_none())
            );

            // One binary search over `m` members per row term, for `m + 1` terms per block.
            let probes = u64::from(u32::BITS - m.leading_zeros());
            let ops = u64::from(blocks) * (u64::from(m + 1) * probes).div_ceil(8);
            let unit =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
                    .weights()
                    .rate(clock::CounterFamily::Detection);
            assert_eq!(charged, ops * u64::from(unit), "blocks={blocks} m={m}");
        }
    }
}

#[test]
fn gub_cover_search_matches_a_per_target_oracle_and_charges_list_lengths_across_ladder() {
    for n in [3_u32, 4, 8, 16] {
        // Clique `t` holds every column but `t`; larger noise cliques and edges overlap them.
        let mut cliques = kernel::structure::CliqueTable::new();
        let lit = |c: u32| kernel::structure::BinaryLiteral {
            column: problem::column::Id::new(c),
            polarity: kernel::structure::BinaryPolarity::One,
        };
        let mut sets: Vec<Vec<u32>> = (0..n)
            .map(|t| (0..n).filter(|&c| c != t).collect())
            .collect();
        sets.push((0..n + 2).filter(|&c| c != 1).collect());
        sets.extend((1..n).map(|c| vec![0, c]));
        for set in &sets {
            cliques.insert(kernel::structure::CliqueRecord {
                members: set.iter().map(|&c| lit(c)).collect(),
                sense: kernel::structure::CliqueSense::AtMostOne,
                support: None,
                validity: kernel::structure::global_validity(),
            });
        }
        let row_id = problem::constraint::Id::new(0);
        let terms: Vec<(u32, i64)> = (0..n).map(|c| (c, i64::from(c % 3) + 1)).collect();

        // Oracle: per target, the smallest exact cover of the others, then the heaviest target.
        let oracle = terms
            .iter()
            .filter_map(|&(t, a)| {
                let (c_idx, rec) = cliques.records().iter().enumerate().find(|(_, r)| {
                    let cols: Vec<u32> = r.members.iter().map(|m| m.column.get()).collect();
                    !cols.contains(&t)
                        && terms.iter().all(|&(c, _)| c == t || cols.contains(&c))
                        && r.members.len() == terms.len() - 1
                })?;
                Some((a, std::cmp::Reverse((c_idx, t)), rec.members.len()))
            })
            .max()
            .map(|(_, std::cmp::Reverse((c_idx, t)), _)| (t, c_idx));

        let mut clk = test_clock();
        let index = plain_cover_index(&cliques);
        let search = clique::cover::CoverSearch {
            row_id,
            cliques: &cliques,
            index: &index,
        };
        let found = search.leave_one_out_cover(&terms, None, &mut clk);
        assert_eq!(found, oracle, "n={n}");

        // Intersecting the incidence lists costs at most a merge of all of them.
        let slots: Vec<u32> = terms.iter().map(|&(c, _)| c).collect();
        let naive: Vec<usize> = (0..cliques.records().len())
            .filter(|&i| {
                slots
                    .iter()
                    .all(|&c| cliques.cliques_of(problem::column::Id::new(c)).contains(&i))
            })
            .collect();
        let mut clk = test_clock();
        let lists = slots
            .iter()
            .map(|&c| cliques.cliques_of(problem::column::Id::new(c)))
            .collect();
        assert_eq!(cover::common_cliques(lists, &mut clk), naive);
        let incidence: usize = slots
            .iter()
            .map(|&c| cliques.cliques_of(problem::column::Id::new(c)).len())
            .sum();
        let unit = u64::from(clk.weights().rate(clock::CounterFamily::Detection));
        let bound = u64::try_from(2 * incidence + slots.len() * 8).unwrap() * unit;
        assert!(clk.spent_sub_ticks() <= bound, "n={n}");
    }
}

#[test]
fn leave_one_out_extremes_match_a_rescan_across_ladder() {
    for k in [2_usize, 3, 8, 31] {
        // Repeating weights exercise ties at both extremes.
        let weights: Vec<i128> = (0..k)
            .map(|i| i128::try_from((i * 7) % 5).unwrap() - 2)
            .collect();
        let low = fix::two_extremes(weights.iter().copied().enumerate(), |a, b| a < b);
        let high = fix::two_extremes(weights.iter().copied().enumerate(), |a, b| a > b);
        for pos in 0..k {
            let others = || {
                weights
                    .iter()
                    .enumerate()
                    .filter(move |&(p, _)| p != pos)
                    .map(|(_, &w)| w)
            };
            assert_eq!(fix::leave_one_out(low, pos), others().min(), "k={k}");
            assert_eq!(fix::leave_one_out(high, pos), others().max(), "k={k}");
        }
    }
}

#[test]
fn large_clique_above_32_members_enters_tarjan_and_equates_literals() {
    let mut b = problem::builder::Builder::new();
    let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    let mut xs = Vec::new();
    for _ in 0..40 {
        xs.push(b.add_binary().unwrap());
    }
    let clique_terms: Vec<_> = xs.iter().map(|&c| (c, 1)).collect();
    b.add_linear_domain(clique_terms, domain::Range::AtMost(1), tag)
        .unwrap();
    let x0 = xs.first().copied().unwrap();
    let x39 = xs.get(39).copied().unwrap();
    b.add_linear_domain(vec![(x0, 1), (x39, 1)], domain::Range::AtLeast(1), tag)
        .unwrap();
    let obj: Vec<_> = xs
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, (i + 1) as i64))
        .collect();
    b.objective(obj).unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();

    assert!(analysis.modified);
    assert!(ws.log.records.iter().any(|rec| {
        matches!(
            rec,
            record::Record::BinaryEquivalent {
                target,
                source,
                relation: record::Relation::Complement,
            } if *target == x39 && *source == x0
        )
    }));
}

#[test]
fn clique_row_tightens_four_plus_terms_to_fixpoint_without_sweep_cliff() {
    let mut b = problem::builder::Builder::new();
    let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    let mut a = Vec::new();
    let mut c = Vec::new();
    for _ in 0..4 {
        let ak = b.add_binary().unwrap();
        let ck = b.add_binary().unwrap();
        b.add_linear_domain(vec![(ak, 1), (ck, 1)], domain::Range::AtMost(1), tag)
            .unwrap();
        a.push(ak);
        c.push(ck);
    }
    let mut big_terms = Vec::new();
    for k in 0..4 {
        big_terms.push((a.get(k).copied().unwrap(), 10));
        big_terms.push((c.get(k).copied().unwrap(), 1));
    }
    b.add_linear_domain(big_terms, domain::Range::AtMost(38), tag)
        .unwrap();
    let obj: Vec<_> = a
        .iter()
        .chain(c.iter())
        .enumerate()
        .map(|(i, &col)| (col, (i + 1) as i64))
        .collect();
    b.objective(obj).unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();

    assert!(analysis.modified);
    assert_eq!(ws.log.counts.coeffs_tightened, 4);
    let tightened_row = ws
        .form
        .rows
        .iter()
        .find(|r| r.live && r.terms.len() == 8)
        .expect("8-term row remains live");
    assert_eq!(tightened_row.upper, Some(10));
}

/// Comparable projection of one `CliqueRowGroup`.
type GroupView = (
    usize,
    bool,
    i128,
    i128,
    i128,
    Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)>,
);

fn group_views(groups: &[tighten::CliqueRowGroup]) -> Vec<GroupView> {
    groups
        .iter()
        .map(|g| {
            (
                g.c_idx,
                g.all_members_present,
                g.const_offset,
                g.min_contrib,
                g.max_contrib,
                g.terms.clone(),
            )
        })
        .collect()
}

/// Direct rescanning oracle for the row clique partition: count hits per clique, visit
/// cliques hit at least twice by descending count then ascending index, and let each claim
/// its still-unassigned terms with the polarity of the column's first entry for it.
fn reference_group_views(
    ws: &working::Working,
    row_orig_id: Option<problem::constraint::Id>,
    terms: &[(u32, i64)],
    col_cliques: &[Vec<(usize, kernel::structure::BinaryPolarity)>],
    cliques: &kernel::structure::CliqueTable,
) -> Vec<GroupView> {
    let excluded = |c_idx: usize| {
        row_orig_id.is_some()
            && cliques
                .records()
                .get(c_idx)
                .is_some_and(|rec| rec.support == row_orig_id)
    };
    let mut hit_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for &(slot, a) in terms {
        if a == 0 || !ws.is_binary(slot) {
            continue;
        }
        for &(c_idx, _) in col_cliques.get(slot as usize).unwrap() {
            if !excluded(c_idx) {
                *hit_counts.entry(c_idx).or_insert(0) += 1;
            }
        }
    }
    let mut multi: Vec<(usize, usize)> = hit_counts
        .into_iter()
        .filter(|&(_, count)| count >= 2)
        .collect();
    multi.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));

    let mut assigned = vec![false; terms.len()];
    let mut out = Vec::new();
    for (c_idx, _) in multi {
        let rec = cliques.records().get(c_idx).unwrap();
        let mut selected = Vec::new();
        let mut const_offset = 0_i128;
        for (t_idx, &(slot, a)) in terms.iter().enumerate() {
            if *assigned.get(t_idx).unwrap() || a == 0 || !ws.is_binary(slot) {
                continue;
            }
            let entries = col_cliques.get(slot as usize).unwrap();
            let Some(&(_, pol)) = entries.iter().find(|e| e.0 == c_idx) else {
                continue;
            };
            let w = i128::from(a);
            let (offset, lit_w) = match pol {
                kernel::structure::BinaryPolarity::One => (0, w),
                kernel::structure::BinaryPolarity::Zero => (w, -w),
            };
            const_offset += offset;
            selected.push((t_idx, slot, pol, lit_w));
        }
        if selected.len() < 2 {
            continue;
        }
        for s in &selected {
            *assigned.get_mut(s.0).unwrap() = true;
        }
        let all_present = selected.len() == rec.members.len()
            && matches!(rec.sense, kernel::structure::CliqueSense::ExactlyOne);
        let lo = selected.iter().map(|s| s.3).min().unwrap();
        let hi = selected.iter().map(|s| s.3).max().unwrap();
        let (min_lit, max_lit) = if all_present {
            (lo, hi)
        } else {
            (lo.min(0), hi.max(0))
        };
        out.push((
            c_idx,
            all_present,
            const_offset,
            const_offset + min_lit,
            const_offset + max_lit,
            selected,
        ));
    }
    out
}

/// Builds `n` binaries with precedence rows `x_i - x_{i+k} <= 0` for `k = 1..=stride`, one
/// dense knapsack row over every column, and the matching clique table: mixed-polarity pair
/// cliques `{x_i = 1, x_{i+k} = 0}`, one `ExactlyOne` triple on the first three columns, and
/// one pair clique supported by the knapsack row itself (which the row must ignore).
fn precedence_knapsack_fixture(
    n: usize,
    stride: usize,
) -> (
    working::Working,
    usize,
    kernel::structure::CliqueTable,
    clock::DetClock,
) {
    let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    let mut b = problem::builder::Builder::new();
    let xs: Vec<_> = (0..n).map(|_| b.add_binary().unwrap()).collect();
    for (i, &xi) in xs.iter().enumerate() {
        for &xj in xs.iter().skip(i + 1).take(stride) {
            b.add_linear_domain(vec![(xi, 1), (xj, -1)], domain::Range::AtMost(0), tag)
                .unwrap();
        }
    }
    let knapsack: Vec<_> = xs
        .iter()
        .enumerate()
        .map(|(i, &x)| (x, i64::try_from(i % 7).unwrap() + 2))
        .collect();
    b.add_linear_domain(
        knapsack,
        domain::Range::AtMost(i64::try_from(n).unwrap()),
        tag,
    )
    .unwrap();
    b.objective(vec![(xs.first().copied().unwrap(), 1)])
        .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let row_idx = ws
        .form
        .rows
        .iter()
        .position(|r| r.terms.len() == n)
        .unwrap();
    let row_id = ws.form.rows.get(row_idx).unwrap().orig_id;

    let lit = |x: problem::column::Id, pol: kernel::structure::BinaryPolarity| {
        kernel::structure::BinaryLiteral::new(x, pol)
    };
    let record = |members: Vec<kernel::structure::BinaryLiteral>,
                  sense: kernel::structure::CliqueSense,
                  support: Option<problem::constraint::Id>| {
        kernel::structure::CliqueRecord {
            members,
            sense,
            support,
            validity: kernel::structure::global_validity(),
        }
    };
    let one = kernel::structure::BinaryPolarity::One;
    let zero = kernel::structure::BinaryPolarity::Zero;
    let mut table = kernel::structure::CliqueTable::new();
    table.insert(record(
        xs.iter().take(3).map(|&x| lit(x, one)).collect(),
        kernel::structure::CliqueSense::ExactlyOne,
        None,
    ));
    table.insert(record(
        xs.iter().skip(3).take(2).map(|&x| lit(x, one)).collect(),
        kernel::structure::CliqueSense::AtMostOne,
        row_id,
    ));
    for (i, &xi) in xs.iter().enumerate() {
        for &xj in xs.iter().skip(i + 1).take(stride) {
            table.insert(record(
                vec![lit(xi, one), lit(xj, zero)],
                kernel::structure::CliqueSense::AtMostOne,
                None,
            ));
        }
    }
    (ws, row_idx, table, clk)
}

#[test]
fn row_clique_partition_matches_rescanning_oracle_and_charges_near_linear_work() {
    for stride in 1..=3_usize {
        // `(charged sub-ticks, row length)` per rung, compared by exact cross-multiplication.
        let mut rung_work: Vec<(u128, u128)> = Vec::new();
        let mut prev_work = 0_u64;
        for n in [100_usize, 1_000, 10_000] {
            let (ws, row_idx, table, mut clk) = precedence_knapsack_fixture(n, stride);
            let (col_cliques, coverage) =
                tighten::index_clique_columns(ws.cols.boxes.len(), &table, None, &mut clk).unwrap();
            assert_eq!(coverage, tighten::ColumnIndexCoverage::Indexed);
            let row = ws.form.rows.get(row_idx).unwrap();
            assert!(
                row.orig_id.is_some(),
                "self-support exclusion needs a row id"
            );

            let before = clk.spent_sub_ticks();
            let groups = coeff::assign_row_clique_groups(
                &ws,
                row.orig_id,
                &row.terms,
                &col_cliques,
                &table,
                None,
                &mut clk,
            )
            .unwrap();
            let work = clk.spent_sub_ticks().saturating_sub(before);

            // Disjoint groups of at least two terms that never use the row's own clique.
            let mut seen = vec![false; row.terms.len()];
            for grp in &groups {
                assert!(grp.terms.len() >= 2);
                assert_ne!(grp.c_idx, 1, "self-supported clique must be ignored");
                for &(t_idx, _, _, _) in &grp.terms {
                    let slot = seen.get_mut(t_idx).unwrap();
                    assert!(!*slot);
                    *slot = true;
                }
            }
            assert!(groups.iter().any(|g| g.c_idx == 0 && g.all_members_present));
            // The oracle is `O(cliques * terms)`; check it on the sizes where that is cheap.
            if n <= 1_000 {
                assert_eq!(
                    group_views(&groups),
                    reference_group_views(&ws, row.orig_id, &row.terms, &col_cliques, &table)
                );
            }

            assert!(work > prev_work, "charged work must grow with the row");
            prev_work = work;
            rung_work.push((u128::from(work), u128::try_from(n).unwrap()));
        }
        // Per-term work `w_i / n_i` may grow by at most 3x between any two rungs.
        for &(w_hi, n_hi) in &rung_work {
            for &(w_lo, n_lo) in &rung_work {
                assert!(
                    w_hi * n_lo <= 3 * w_lo * n_hi,
                    "per-term work must stay near-linear across the ladder: {rung_work:?}"
                );
            }
        }
    }
}

#[test]
fn row_clique_partition_and_index_stop_smoothly_on_expiry_or_cancellation() {
    let (ws, row_idx, table, mut clk) = precedence_knapsack_fixture(200, 2);
    let row = ws.form.rows.get(row_idx).unwrap();
    let (col_cliques, _) =
        tighten::index_clique_columns(ws.cols.boxes.len(), &table, None, &mut clk).unwrap();

    // An exhausted frame skips the row instead of partitioning it.
    {
        let mut frame = clk.push_frame_sub_ticks(0);
        let expired = frame.clock_mut();
        assert!(
            tighten::index_clique_columns(ws.cols.boxes.len(), &table, None, expired).is_none()
        );
        assert!(
            coeff::assign_row_clique_groups(
                &ws,
                row.orig_id,
                &row.terms,
                &col_cliques,
                &table,
                None,
                expired,
            )
            .is_none()
        );
    }

    let cancel = clock::CancelToken::new();
    cancel.cancel();
    assert!(
        tighten::index_clique_columns(ws.cols.boxes.len(), &table, Some(&cancel), &mut clk)
            .is_none()
    );
    assert!(
        coeff::assign_row_clique_groups(
            &ws,
            row.orig_id,
            &row.terms,
            &col_cliques,
            &table,
            Some(&cancel),
            &mut clk,
        )
        .is_none()
    );

    // A table whose members lie outside the working columns indexes nothing.
    let (empty_cols, coverage) = tighten::index_clique_columns(0, &table, None, &mut clk).unwrap();
    assert!(empty_cols.is_empty());
    assert_eq!(coverage, tighten::ColumnIndexCoverage::Empty);
}

#[test]
fn implication_graph_matches_ordered_map_adjacency_across_scaling_ladder() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = |bound: u32| -> u32 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        u32::try_from((state >> 33) % u64::from(bound)).unwrap()
    };
    for k in 1_u32..=3 {
        for (nodes, edge_count) in [(4_u32, 6_usize), (40, 150), (400, 2_000)] {
            let nodes = nodes.saturating_mul(k);
            let edge_count = edge_count.saturating_mul(usize::try_from(k).unwrap());
            let mut edges = Vec::new();
            for _ in 0..edge_count {
                edges.push((next(nodes), next(nodes)));
            }
            // Duplicates and self-loops must collapse exactly as the ordered-map form does.
            if let Some(&first) = edges.first() {
                edges.push(first);
                edges.push((first.0, first.0));
            }

            let mut reference: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
            for &(u, v) in &edges {
                reference.entry(u).or_default().push(v);
            }
            for list in reference.values_mut() {
                list.sort_unstable();
                list.dedup();
            }
            let ref_bound = reference
                .iter()
                .flat_map(|(&u, nbrs)| core::iter::once(u).chain(nbrs.iter().copied()))
                .max()
                .map_or(0, |m| usize::try_from(m).unwrap() + 1);

            let graph = clique::scc::ImplicationGraph::from_edges(edges);
            assert_eq!(graph.is_empty(), reference.is_empty());
            assert_eq!(graph.node_bound(), ref_bound);
            let ref_sources: Vec<u32> = reference.keys().copied().collect();
            assert_eq!(graph.sources(), ref_sources.as_slice());
            for u in 0..nodes.saturating_add(2) {
                let expected = reference.get(&u).map_or(&[][..], Vec::as_slice);
                assert_eq!(graph.neighbors(u), expected);
                for v in 0..nodes.saturating_add(2) {
                    assert_eq!(graph.has_edge(u, v), expected.contains(&v));
                }
            }
        }
    }
    let empty = clique::scc::ImplicationGraph::from_edges(Vec::new());
    assert!(empty.is_empty());
    assert_eq!(empty.node_bound(), 0);
    assert!(empty.sources().is_empty());
    assert!(empty.neighbors(0).is_empty());
}

/// Deterministic generator for the cover-index fixtures.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next()).unwrap() % n.max(1)
    }
}

#[derive(Clone, Copy, Debug)]
enum WeightProfile {
    Geometric,
    Uniform,
    TwoLevel,
    Equal,
}

fn profile_weights(profile: WeightProfile, n: usize, rng: &mut Lcg) -> Vec<i64> {
    let mut geo = 4_000_i64;
    (0..n)
        .map(|i| match profile {
            WeightProfile::Geometric => {
                geo = geo * 97 / 100 + 1;
                geo
            }
            WeightProfile::Uniform => 1 + i64::try_from(rng.below(100)).unwrap(),
            WeightProfile::TwoLevel if i < n / 4 => 60 + i64::try_from(rng.below(5)).unwrap(),
            WeightProfile::TwoLevel => 15 + i64::try_from(rng.below(5)).unwrap(),
            WeightProfile::Equal => 10,
        })
        .collect()
}

/// `k` knapsack rows of `n` items over shared columns, a `>=` row and a row with negated
/// terms, a duplicate of the first, packing rows over heavy prefixes (some subsuming stars),
/// a partitioning row, cardinality rows, and continuous targets.
struct StarFixture {
    prob: problem::Problem,
    /// Columns of each knapsack row, heaviest first.
    rows: Vec<Vec<problem::column::Id>>,
    targets: Vec<problem::column::Id>,
    row_ids: Vec<problem::constraint::Id>,
}

fn star_fixture(n: usize, k: usize, profile: WeightProfile, rng: &mut Lcg) -> StarFixture {
    linked_star_fixture(n, k, profile, 0, rng)
}

/// [`star_fixture`] plus `links` rows `z - 5 x_a - 5 x_b <= 0` per knapsack row over
/// disjoint heavy pairs, each `z` a fresh target.
fn linked_star_fixture(
    n: usize,
    k: usize,
    profile: WeightProfile,
    links: usize,
    rng: &mut Lcg,
) -> StarFixture {
    let mut b = problem::builder::Builder::new();
    let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    let shared: Vec<_> = (0..n + n / 2).map(|_| b.add_binary().unwrap()).collect();
    let complement: Vec<_> = (0..n).map(|_| b.add_binary().unwrap()).collect();
    let negated: Vec<_> = (0..n).map(|_| b.add_binary().unwrap()).collect();
    let targets: Vec<_> = (0..2).map(|_| b.add_continuous(0, 100).unwrap()).collect();
    let mut rows = Vec::new();
    let mut row_ids = Vec::new();
    let mut first_row = None;
    // `k` `<=` rows share columns; a `>=` row and a row with negated terms get their own,
    // since their conflicts on `x = 0` literals would contradict the packing rows.
    for r in 0..k + 2 {
        let mut cols = match r.checked_sub(k) {
            None => shared.clone(),
            Some(0) => complement.clone(),
            Some(_) => negated.clone(),
        };
        for i in (1..cols.len()).rev() {
            cols.swap(i, rng.below(i + 1));
        }
        cols.truncate(n);
        let mut w = profile_weights(profile, n, rng);
        w.sort_unstable_by(|a, b| b.cmp(a));
        let w1 = *w.get(1).unwrap();
        let cap = w1 + *w.get(n / 3).unwrap() + i64::try_from(rng.below(3)).unwrap();
        let total: i64 = w.iter().sum();
        // Negating a term and shifting the bound moves its conflicts to `x = 0`.
        let negate = |i: usize| r == k + 1 && i % 4 == 1;
        let shift: i64 = (0..n)
            .filter(|&i| negate(i))
            .map(|i| *w.get(i).unwrap())
            .sum();
        let terms: Vec<_> = cols
            .iter()
            .zip(&w)
            .enumerate()
            .map(|(i, (&c, &a))| (c, if negate(i) { -a } else { a }))
            .collect();
        let range = if r == k {
            // sum w (1 - x) <= cap  <=>  sum w x >= total - cap.
            domain::Range::AtLeast(total - cap)
        } else {
            domain::Range::AtMost(cap - shift)
        };
        if first_row.is_none() {
            first_row = Some((terms.clone(), range));
        }
        row_ids.push(b.add_linear_domain(terms, range, tag).unwrap());
        rows.push(cols);
    }
    let (terms, range) = first_row.unwrap();
    row_ids.push(b.add_linear_domain(terms, range, tag).unwrap());
    // Packing rows over heavy prefixes of the shared rows, plus one partitioning row.
    for (r, cols) in rows.iter().take(k).enumerate() {
        for extra in 0..3 {
            let heavy = 1 + rng.below(n / 2 + 1);
            let mut set: Vec<_> = cols.iter().take(heavy).copied().collect();
            set.push(*cols.get(rng.below(n)).unwrap());
            set.sort_unstable();
            set.dedup();
            if set.len() < 2 {
                continue;
            }
            let range = if r == 0 && extra == 0 {
                domain::Range::Equal(1)
            } else {
                domain::Range::AtMost(1)
            };
            let terms = set.iter().map(|&c| (c, 1)).collect();
            row_ids.push(b.add_linear_domain(terms, range, tag).unwrap());
        }
        let card: Vec<_> = cols.iter().rev().take(3).copied().collect();
        row_ids.push(
            b.add_cardinality(card, problem::constraint::CardinalitySense::AtMost, 1, tag)
                .unwrap(),
        );
    }
    let mut targets = targets;
    for cols in rows.iter().take(k) {
        for pair in cols.chunks(2).take(links) {
            let z = b.add_continuous(0, 100).unwrap();
            let mut terms = vec![(z, 1)];
            terms.extend(pair.iter().map(|&c| (c, -5)));
            row_ids.push(
                b.add_linear_domain(terms, domain::Range::AtMost(0), tag)
                    .unwrap(),
            );
            targets.push(z);
        }
    }
    let all = shared.iter().chain(&complement).chain(&negated);
    b.objective(all.map(|&c| (c, 1)).collect()).unwrap();
    StarFixture {
        prob: b.build().unwrap(),
        rows,
        targets,
        row_ids,
    }
}

/// Occurrences of column `col` among the sorted members of `rec`.
fn column_count(rec: &kernel::structure::CliqueRecord, col: u32) -> usize {
    rec.members.iter().filter(|m| m.column.get() == col).count()
}

/// Exhaustive scan of [`clique::cover::CoverSearch::covering_clique`].
fn oracle_cover(
    cliques: &kernel::structure::CliqueTable,
    row_id: problem::constraint::Id,
    target: u32,
    terms: &[(u32, i64)],
) -> Option<usize> {
    let mut best: Option<(cover::CoverKey, std::cmp::Reverse<usize>)> = None;
    for (c_idx, rec) in cliques.records().iter().enumerate() {
        if rec.support == Some(row_id)
            || column_count(rec, target) > 0
            || terms.iter().any(|&(c, _)| column_count(rec, c) != 1)
        {
            continue;
        }
        let cand = (
            cover::cover_key(rec, terms.len(), 0),
            std::cmp::Reverse(c_idx),
        );
        best = best.max(Some(cand));
    }
    best.map(|(_, std::cmp::Reverse(c_idx))| c_idx)
}

/// Exhaustive scan of [`clique::cover::CoverSearch::leave_one_out_cover`].
fn oracle_leave_one_out(
    cliques: &kernel::structure::CliqueTable,
    row_id: problem::constraint::Id,
    terms: &[(u32, i64)],
) -> Option<(u32, usize)> {
    let mut best: Option<(cover::CoverKey, std::cmp::Reverse<(usize, u32)>)> = None;
    for (c_idx, rec) in cliques.records().iter().enumerate() {
        if rec.support == Some(row_id) || terms.iter().any(|&(c, _)| column_count(rec, c) > 1) {
            continue;
        }
        let missing: Vec<_> = terms
            .iter()
            .filter(|&&(c, _)| column_count(rec, c) == 0)
            .collect();
        let &[&(t, a)] = missing.as_slice() else {
            continue;
        };
        let key = cover::cover_key(rec, terms.len() - 1, a.unsigned_abs());
        best = best.max(Some((key, std::cmp::Reverse((c_idx, t)))));
    }
    best.map(|(_, std::cmp::Reverse((c_idx, t)))| (t, c_idx))
}

/// Distinct columns of `row`, biased toward its heavy prefix.
fn sample_terms(row: &[problem::column::Id], len: usize, rng: &mut Lcg) -> Vec<(u32, i64)> {
    let mut cols: Vec<u32> = Vec::new();
    for _ in 0..4 * len {
        if cols.len() == len {
            break;
        }
        let span = rng.below(row.len()) + 1;
        let pos = rng.below(span);
        let c = row.get(pos).unwrap().get();
        if !cols.contains(&c) {
            cols.push(c);
        }
    }
    cols.sort_unstable();
    cols.iter()
        .map(|&c| (c, 1 + i64::try_from(rng.below(4)).unwrap()))
        .collect()
}

#[test]
fn star_family_cover_matches_exhaustive_oracle_across_ladder() {
    let mut rng = Lcg(7);
    let (mut family_hits, mut subsumed_stars, mut queries) = (0_usize, 0_usize, 0_usize);
    let (mut models, mut plain_hits) = (0_usize, 0_usize);
    for n in [4_usize, 16, 64, 256] {
        for profile in [
            WeightProfile::Geometric,
            WeightProfile::Uniform,
            WeightProfile::TwoLevel,
            WeightProfile::Equal,
        ] {
            for k in [1_usize, 2, 3] {
                let fx = star_fixture(n, k, profile, &mut rng);
                let mut clk = test_clock();
                let mut ws = working::Working::from_problem(&fx.prob, None, &mut clk).unwrap();
                let analysis =
                    clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();
                models += 1;
                let cliques = &analysis.cliques;
                let owned: std::collections::BTreeSet<usize> = analysis
                    .cover
                    .families
                    .iter()
                    .flat_map(|f| f.primary.iter().chain(f.stars.iter().flatten()))
                    .copied()
                    .collect();
                subsumed_stars += analysis
                    .cover
                    .families
                    .iter()
                    .map(|f| f.stars.iter().filter(|s| s.is_none()).count())
                    .sum::<usize>();
                let mut ids = fx.row_ids.clone();
                ids.push(problem::constraint::Id::new(u32::MAX - 1));
                for q in 0..120 {
                    let row = fx.rows.get(q % fx.rows.len()).unwrap();
                    let row_id = *ids.get(rng.below(ids.len())).unwrap();
                    let search = clique::cover::CoverSearch {
                        row_id,
                        cliques,
                        index: &analysis.cover,
                    };
                    let ctx = format!("n={n} {profile:?} k={k} q={q}");

                    let terms = sample_terms(row, 2 + q % 3, &mut rng);
                    let target = if q % 2 == 0 {
                        fx.targets.get(q % fx.targets.len()).unwrap().get()
                    } else {
                        row.get(rng.below(row.len())).unwrap().get()
                    };
                    if terms.len() >= 2 && terms.iter().all(|&(c, _)| c != target) {
                        let found = search.covering_clique(target, &terms, &mut clk);
                        assert_eq!(
                            found,
                            oracle_cover(cliques, row_id, target, &terms),
                            "{ctx}"
                        );
                        family_hits += usize::from(found.is_some_and(|c| owned.contains(&c)));
                        plain_hits += usize::from(found.is_some_and(|c| !owned.contains(&c)));
                        queries += 1;
                    }

                    let terms = sample_terms(row, 3 + q % 3, &mut rng);
                    if terms.len() >= 3 {
                        let found = search.leave_one_out_cover(&terms, None, &mut clk);
                        assert_eq!(
                            found,
                            oracle_leave_one_out(cliques, row_id, &terms),
                            "{ctx}"
                        );
                        family_hits += usize::from(found.is_some_and(|(_, c)| owned.contains(&c)));
                        plain_hits += usize::from(found.is_some_and(|(_, c)| !owned.contains(&c)));
                        queries += 1;
                    }
                }
            }
        }
    }
    // The ladder must exercise family answers and stars lost to subsumption.
    assert_eq!(models, 48);
    assert!(
        family_hits > 0 && plain_hits > 0,
        "{family_hits}/{plain_hits}/{queries}"
    );
    assert!(subsumed_stars > 0);
}

#[test]
fn star_family_cover_charge_is_sublinear_in_family_size() {
    // `sum (2n - i) x_i <= 3n`: items below `n / 2` pairwise conflict and tail item `k`
    // reaches `n - k - 1`, so item 0 sits in about `n / 2` stars. A scan of its cliques grows
    // with `n`; the family lookup grows with `log n`.
    let mut charges = Vec::new();
    for n in [16_i64, 64, 256, 1024] {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let cols: Vec<_> = (0..n).map(|_| b.add_binary().unwrap()).collect();
        let target = b.add_continuous(0, 100).unwrap();
        let terms = cols.iter().zip(0..).map(|(&c, i)| (c, 2 * n - i)).collect();
        b.add_linear_domain(terms, domain::Range::AtMost(3 * n), tag)
            .unwrap();
        b.objective(cols.iter().map(|&c| (c, 1)).collect()).unwrap();
        let prob = b.build().unwrap();
        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();
        let col = |i: usize| cols.get(i).unwrap().get();
        let degree = analysis
            .cliques
            .cliques_of(cols.first().copied().unwrap())
            .len();
        assert!(
            degree * 2 >= usize::try_from(n).unwrap() - 2,
            "n={n}: {degree}"
        );
        let cutoff = analysis.cover.families.first().unwrap().cutoff;

        let search = clique::cover::CoverSearch {
            row_id: problem::constraint::Id::new(u32::MAX - 1),
            cliques: &analysis.cliques,
            index: &analysis.cover,
        };
        let pair = [(col(0), 1), (col(1), 1)];
        let triple = [(col(0), 1), (col(1), 2), (col(cutoff + 1), 3)];
        let before = clk.spent_sub_ticks();
        let cover = search.covering_clique(target.get(), &pair, &mut clk);
        let loo = search.leave_one_out_cover(&triple, None, &mut clk);
        charges.push((n, clk.spent_sub_ticks() - before));
        let row_id = search.row_id;
        assert_eq!(
            cover,
            oracle_cover(&analysis.cliques, row_id, target.get(), &pair)
        );
        assert_eq!(
            loo,
            oracle_leave_one_out(&analysis.cliques, row_id, &triple)
        );
        assert!(cover.is_some() && loo.is_some(), "n={n}");
    }
    let (n0, c0) = *charges.first().unwrap();
    let log = |n: i64| u64::try_from(cover::ceil_log2(usize::try_from(n).unwrap())).unwrap();
    for &(n, c) in &charges {
        assert!(c * log(n0) <= c0 * log(n), "n={n}: {c} vs n={n0}: {c0}");
    }
}

#[test]
fn gub_link_count_is_monotone_in_frame_without_cliff() {
    for k in [1_usize, 2, 3] {
        let mut rng = Lcg(23);
        let links = 4;
        let fx = linked_star_fixture(48, k, WeightProfile::Geometric, links, &mut rng);
        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&fx.prob, None, &mut clk).unwrap();
        let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();
        let count_links = |clk: &mut clock::DetClock| {
            let mut gubs = kernel::structure::GubTable::new();
            clique::extract_gub_links(
                &ws,
                &analysis.cliques,
                &analysis.cover,
                &mut gubs,
                kernel::structure::global_validity(),
                None,
                clk,
            );
            gubs.links()
                .iter()
                .filter(|g| fx.targets.contains(&g.target))
                .count()
        };
        let mut clk = test_clock();
        let full = count_links(&mut clk);
        let cost = clk.spent_sub_ticks();
        assert_eq!(full, k * links, "k={k}");

        // Rows are linked in order and completed links are kept, so a larger frame never
        // finds fewer links.
        let mut last = 0;
        for share in [1_u64, 2, 4, 8, 16, 32, 64] {
            let mut clk = test_clock();
            let mut frame = clk.push_frame_sub_ticks(cost * share / 64);
            let found = count_links(frame.clock_mut());
            assert!(found >= last, "k={k} share={share}: {found} < {last}");
            last = found;
        }
        assert_eq!(last, full, "k={k}");
    }
}

#[test]
fn tighten_row_coefficients_avoids_duplicate_sweep_zero_clock_charge_ladder() {
    for &len in &[16_usize, 64, 256] {
        let mut b = problem::builder::Builder::new();
        let mut cols = Vec::with_capacity(len);
        for _ in 0..len {
            cols.push(b.add_binary().unwrap());
        }
        let (Some(&c0), Some(&c1)) = (cols.first(), cols.get(1)) else {
            panic!("expected at least 2 columns");
        };
        b.add_linear_domain(
            vec![(c0, 1), (c1, 1)],
            domain::Range::AtMost(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
        let row_terms: Vec<_> = cols.iter().map(|&c| (c, 1_i64)).collect();
        b.add_linear_domain(
            row_terms,
            domain::Range::AtMost(i64::try_from(len).unwrap()),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .unwrap();
        let prob = b.build().unwrap();

        let mut ws_clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut ws_clk).unwrap();

        let mut cliques = kernel::structure::CliqueTable::new();
        let _ = cliques.insert(kernel::structure::CliqueRecord {
            members: vec![
                kernel::structure::BinaryLiteral {
                    column: c0,
                    polarity: kernel::structure::BinaryPolarity::One,
                },
                kernel::structure::BinaryLiteral {
                    column: c1,
                    polarity: kernel::structure::BinaryPolarity::One,
                },
            ],
            sense: kernel::structure::CliqueSense::AtMostOne,
            support: None,
            validity: kernel::structure::global_validity(),
        });
        let mut col_cliques = vec![Vec::new(); len];
        if let Some(list) = col_cliques.first_mut() {
            list.push((0, kernel::structure::BinaryPolarity::One));
        }
        if let Some(list) = col_cliques.get_mut(1) {
            list.push((0, kernel::structure::BinaryPolarity::One));
        }

        let mut clk = test_clock();
        let before = clk.spent_sub_ticks();
        let mut scratch = coeff::CliqueScratch::default();
        let mut groups = Vec::new();
        let mut assign_clk = test_clock();
        let row_ref = ws.form.rows.get(1).expect("row 1");
        let ok = coeff::assign_row_clique_groups_into(
            &ws,
            row_ref.orig_id,
            &row_ref.terms,
            &col_cliques,
            &cliques,
            &mut scratch,
            &mut groups,
            None,
            &mut assign_clk,
        );
        assert!(ok, "len={len}");
        scratch.term_group.clear();
        scratch.term_group.resize(row_ref.terms.len(), None);
        for (g_idx, grp) in groups.iter().enumerate() {
            for &(t_idx, _, _, _) in &grp.terms {
                if let Some(slot) = scratch.term_group.get_mut(t_idx) {
                    *slot = Some(g_idx);
                }
            }
        }
        let span =
            coeff::compute_clique_row_span(&ws, &row_ref.terms, &scratch.term_group, &groups)
                .expect("span");
        let changed = coeff::tighten_row_coefficients_reusing_groups(
            &mut ws,
            1,
            &mut groups,
            span,
            &mut scratch,
            None,
            &mut clk,
        );
        scratch.recycle_groups(&mut groups);
        assert!(!changed, "len={len}");
        let spent = clk.spent_sub_ticks().saturating_sub(before);

        let mut expected_clk = test_clock();
        expected_clk.record(
            clock::CounterFamily::Detection,
            u64::try_from(len.div_ceil(8).saturating_add(5)).unwrap(),
        );
        assert_eq!(spent, expected_clk.spent_sub_ticks(), "len={len}");
    }
}

#[test]
fn find_subsuming_clique_handles_u64_mask_collision() {
    let lit = |c: u32| kernel::structure::BinaryLiteral {
        column: problem::column::Id::new(c),
        polarity: kernel::structure::BinaryPolarity::One,
    };
    let mut kept = kernel::structure::CliqueTable::new();
    // Columns 0 and 32 map to the same bit (`literal_node_id & 63`) since node_id = 2 * col;
    // column 65 exercises members beyond column 64 while keeping `sup_members` strictly sorted.
    let sup_members = vec![lit(0), lit(1), lit(32), lit(65)];
    let _ = kept.insert(kernel::structure::CliqueRecord {
        members: sup_members.clone(),
        sense: kernel::structure::CliqueSense::AtMostOne,
        support: None,
        validity: kernel::structure::global_validity(),
    });
    let sup_mask = clique::extract_cards::literal_mask(&sup_members);
    let kept_masks = vec![sup_mask];
    let mut lit_to_kept: Vec<Vec<usize>> = vec![Vec::new(); 132];
    for &m in &sup_members {
        let node = fix::literal_node_id(m) as usize;
        if let Some(list) = lit_to_kept.get_mut(node) {
            list.push(0);
        }
    }
    // Register candidate literals in `lit_to_kept` so lookup proceeds to the mask/subset check.
    for extra in [lit(64), lit(3), lit(4)] {
        if let Some(list) = lit_to_kept.get_mut(fix::literal_node_id(extra) as usize) {
            list.push(0);
        }
    }
    let cand_miss = vec![lit(0), lit(64)];
    assert_eq!(
        clique::extract_cards::literal_mask(&cand_miss) & !sup_mask,
        0,
        "fixture must collide on the 64-bit literal mask"
    );
    let mut clk = test_clock();
    assert_eq!(
        clique::extract_cards::find_subsuming_clique(
            &cand_miss,
            clique::extract_cards::literal_mask(&cand_miss),
            kept.records(),
            &kept_masks,
            &lit_to_kept,
            None,
            &mut clk,
        ),
        None
    );

    // True subset sharing the colliding mask must still be detected as subsumed.
    let cand_hit = vec![lit(0), lit(32)];
    assert_eq!(
        clique::extract_cards::literal_mask(&cand_hit) & !sup_mask,
        0
    );
    assert_eq!(
        clique::extract_cards::find_subsuming_clique(
            &cand_hit,
            clique::extract_cards::literal_mask(&cand_hit),
            kept.records(),
            &kept_masks,
            &lit_to_kept,
            None,
            &mut clk,
        ),
        Some(4)
    );

    // Disjoint non-colliding candidate exercises the non-matching mask branch.
    let cand_disjoint = vec![lit(3), lit(4)];
    let disjoint_mask = clique::extract_cards::literal_mask(&cand_disjoint);
    assert!(cand_disjoint.iter().all(|m| !sup_members.contains(m)));
    assert_ne!(disjoint_mask & !sup_mask, 0);
    assert_eq!(
        clique::extract_cards::find_subsuming_clique(
            &cand_disjoint,
            disjoint_mask,
            kept.records(),
            &kept_masks,
            &lit_to_kept,
            None,
            &mut clk,
        ),
        None
    );

    // Passing a true subset with a mismatching mask must still return None, distinguishing a
    // working mask filter from a disabled one (which would fall through to `is_sorted_subset`).
    assert_eq!(
        clique::extract_cards::find_subsuming_clique(
            &cand_hit,
            disjoint_mask,
            kept.records(),
            &kept_masks,
            &lit_to_kept,
            None,
            &mut clk,
        ),
        None
    );
}

#[test]
fn is_sorted_subset_covers_endpoint_and_binary_search_paths() {
    let lit = |c: u32| kernel::structure::BinaryLiteral {
        column: problem::column::Id::new(c),
        polarity: kernel::structure::BinaryPolarity::One,
    };
    let lit_zero = |c: u32| kernel::structure::BinaryLiteral {
        column: problem::column::Id::new(c),
        polarity: kernel::structure::BinaryPolarity::Zero,
    };
    let sup: Vec<_> = (10_u32..410).step_by(2).map(lit).collect();
    // Empty and single-element edge cases.
    assert!(clique::extract_cards::is_sorted_subset(&[], &sup));
    assert!(clique::extract_cards::is_sorted_subset(&[], &[]));
    assert!(!clique::extract_cards::is_sorted_subset(&[lit(10)], &[]));
    assert!(clique::extract_cards::is_sorted_subset(&[lit(10)], &sup));
    assert!(!clique::extract_cards::is_sorted_subset(&[lit(11)], &sup));
    // Mixed polarity must not match same column with opposite polarity.
    let mut mixed_sup = vec![lit_zero(10), lit(10), lit_zero(12), lit(14)];
    mixed_sup.sort();
    assert!(clique::extract_cards::is_sorted_subset(
        &[lit_zero(10), lit(14)],
        &mixed_sup
    ));
    assert!(!clique::extract_cards::is_sorted_subset(
        &[lit_zero(10), lit(12)],
        &mixed_sup
    ));
    // Endpoint rejection (before first and after last).
    assert!(!clique::extract_cards::is_sorted_subset(
        &[lit(8), lit(12)],
        &sup
    ));
    assert!(!clique::extract_cards::is_sorted_subset(
        &[lit(12), lit(410)],
        &sup
    ));
    // Sparse subsets trigger binary-search branch (sup_rem >= 64 * sub_rem and >= 16).
    assert!(clique::extract_cards::is_sorted_subset(
        &[lit(10), lit(200), lit(408)],
        &sup
    ));
    assert!(!clique::extract_cards::is_sorted_subset(
        &[lit(10), lit(201), lit(408)],
        &sup
    ));
    // Dense subset exercises linear branch.
    let dense_hit: Vec<_> = (20_u32..80).step_by(2).map(lit).collect();
    assert!(clique::extract_cards::is_sorted_subset(&dense_hit, &sup));
    let mut dense_miss = dense_hit;
    dense_miss.push(lit(81));
    assert!(!clique::extract_cards::is_sorted_subset(&dense_miss, &sup));
}

#[test]
fn find_subsuming_clique_breaks_once_length_drops_below_candidate() {
    let lit = |c: u32| kernel::structure::BinaryLiteral {
        column: problem::column::Id::new(c),
        polarity: kernel::structure::BinaryPolarity::One,
    };
    let mut kept = kernel::structure::CliqueTable::new();
    let specs = [
        vec![lit(0), lit(1), lit(2), lit(3), lit(4)],
        vec![lit(0), lit(1), lit(2), lit(5)],
        vec![lit(0), lit(1), lit(6), lit(7)],
        vec![lit(0), lit(8), lit(9)],
        vec![lit(0), lit(10)],
    ];
    let mut kept_masks = Vec::with_capacity(specs.len());
    let mut lit_to_kept: Vec<Vec<usize>> = vec![Vec::new(); 32];
    for members in &specs {
        let mask = clique::extract_cards::literal_mask(members);
        let idx = kept.insert(kernel::structure::CliqueRecord {
            members: members.clone(),
            sense: kernel::structure::CliqueSense::AtMostOne,
            support: None,
            validity: kernel::structure::global_validity(),
        });
        kept_masks.push(mask);
        for &m in members {
            if let Some(list) = lit_to_kept.get_mut(fix::literal_node_id(m) as usize) {
                list.push(idx);
            }
        }
    }
    // Register extra literals so every literal in `cand_miss` shares the full list `[0, 1, 2, 3, 4]`.
    for extra in [lit(11), lit(12), lit(13)] {
        if let Some(list) = lit_to_kept.get_mut(fix::literal_node_id(extra) as usize) {
            *list = vec![0, 1, 2, 3, 4];
        }
    }

    let cand_miss = vec![lit(0), lit(11), lit(12), lit(13)];
    let mut clk = test_clock();
    let res_miss = clique::extract_cards::find_subsuming_clique(
        &cand_miss,
        clique::extract_cards::literal_mask(&cand_miss),
        kept.records(),
        &kept_masks,
        &lit_to_kept,
        None,
        &mut clk,
    );
    assert_eq!(res_miss, None);

    let mut expected_clk = test_clock();
    for _ in 0..3 {
        expected_clk.record(clock::CounterFamily::Detection, 1);
    }
    assert_eq!(clk.spent_sub_ticks(), expected_clk.spent_sub_ticks());

    let cand_hit_len4 = vec![lit(0), lit(1), lit(6), lit(7)];
    let mut clk_hit4 = test_clock();
    assert_eq!(
        clique::extract_cards::find_subsuming_clique(
            &cand_hit_len4,
            clique::extract_cards::literal_mask(&cand_hit_len4),
            kept.records(),
            &kept_masks,
            &lit_to_kept,
            None,
            &mut clk_hit4,
        ),
        Some(4)
    );

    let cand_hit_len5 = vec![lit(0), lit(2), lit(4)];
    let mut clk_hit5 = test_clock();
    assert_eq!(
        clique::extract_cards::find_subsuming_clique(
            &cand_hit_len5,
            clique::extract_cards::literal_mask(&cand_hit_len5),
            kept.records(),
            &kept_masks,
            &lit_to_kept,
            None,
            &mut clk_hit5,
        ),
        Some(5)
    );

    let cand_hit_len3 = vec![lit(0), lit(8), lit(9)];
    let mut clk_hit3 = test_clock();
    assert_eq!(
        clique::extract_cards::find_subsuming_clique(
            &cand_hit_len3,
            clique::extract_cards::literal_mask(&cand_hit_len3),
            kept.records(),
            &kept_masks,
            &lit_to_kept,
            None,
            &mut clk_hit3,
        ),
        Some(3)
    );

    // An unsorted candidate list `[3, 1]` on every literal confirms early termination stops at
    // index 3 (len 3 < 4) instead of skipping to index 1 (len 4, which subsumes `cand_stop`).
    let mut unsorted_lists = lit_to_kept;
    for l in [lit(0), lit(1), lit(2), lit(5)] {
        if let Some(list) = unsorted_lists.get_mut(fix::literal_node_id(l) as usize) {
            *list = vec![3, 1];
        }
    }
    let cand_stop = vec![lit(0), lit(1), lit(2), lit(5)];
    let mut clk_stop = test_clock();
    assert_eq!(
        clique::extract_cards::find_subsuming_clique(
            &cand_stop,
            clique::extract_cards::literal_mask(&cand_stop),
            kept.records(),
            &kept_masks,
            &unsorted_lists,
            None,
            &mut clk_stop,
        ),
        None
    );
    assert_eq!(clk_stop.spent_sub_ticks(), 0);
}

fn binary_edge(
    trigger: (problem::column::Id, bool),
    implied: (problem::column::Id, bool),
) -> kernel::structure::ImplicationEdge {
    let literal = |(column, one): (problem::column::Id, bool)| {
        if one {
            kernel::trail::Literal::lower(column, 1)
        } else {
            kernel::trail::Literal::upper(column, 0)
        }
    };
    kernel::structure::ImplicationEdge {
        trigger: literal(trigger),
        implied: literal(implied),
        support: None,
        validity: kernel::structure::global_validity(),
    }
}

/// Runs the registered SCC rule and returns its progress flag and charged sub-ticks.
fn run_scc_rule(
    prob: &problem::Problem,
    ws: &mut working::Working,
    state: &mut Option<clique::CliqueAnalysis>,
    cap: u64,
) -> (bool, u64) {
    let mut clk = test_clock();
    let mut ctx = crate::RuleContext {
        problem: prob,
        policy: policy::PresolvePolicy::default(),
        acceptance: space::Acceptance::Every,
        cancel: None,
        clique_state: state,
        decomposition: None,
    };
    let yld = crate::PresolveRuleRegistry::standard()
        .run_rule(
            ablation::PresolveRuleId::ImplicationScc,
            ws,
            &mut ctx,
            &ablation::AblationOverrides::default(),
            cap,
            &mut clk,
        )
        .unwrap()
        .unwrap();
    let crate::RuleStatus::Completed { progressed } = yld.status else {
        panic!("SCC rule must complete: {:?}", yld.status);
    };
    (progressed, clk.spent_sub_ticks())
}

#[test]
fn implication_scc_rule_skips_settled_tables_and_reruns_after_any_change() {
    const CAP: u64 = 1 << 24;
    let mut b = problem::builder::Builder::new();
    let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    let [x0, x1, x2] = std::array::from_fn(|_| b.add_binary().unwrap());
    let free = b.add_integer(0, 9).unwrap();
    b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtMost(1), tag)
        .unwrap();
    b.objective(vec![(x0, 1), (x1, 1), (x2, 1)]).unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let mut state = Some(clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap());

    // The extraction pass already settled its own edges, so the rule has nothing to rebuild.
    assert!(!state.as_ref().unwrap().implications.edges().is_empty());
    assert_eq!(run_scc_rule(&prob, &mut ws, &mut state, CAP), (false, 0));

    // New edges close the cycle `x0 <=> x2`: the pass runs once, then skips.
    let table = &mut state.as_mut().unwrap().implications;
    table.insert(binary_edge((x0, true), (x2, true)));
    table.insert(binary_edge((x2, true), (x0, true)));
    let (progressed, ticks) = run_scc_rule(&prob, &mut ws, &mut state, CAP);
    assert!(progressed && ticks > 0);
    let records = ws.log.records.clone();
    let rows = ws.form.rows.len();
    assert_eq!(run_scc_rule(&prob, &mut ws, &mut state, CAP), (false, 0));
    assert_eq!(ws.log.records, records);
    assert_eq!(ws.form.rows.len(), rows);

    // A table edit reruns the pass even when it leaves the edge count unchanged.
    state.as_mut().unwrap().implications.retain_with(|_| true);
    assert!(run_scc_rule(&prob, &mut ws, &mut state, CAP).1 > 0);
    assert_eq!(run_scc_rule(&prob, &mut ws, &mut state, CAP), (false, 0));

    // So does a model change.
    let update = ws.tighten_bound(
        free.get(),
        domain::Side::Upper,
        5,
        record::Fixing::Implication,
        None,
    );
    assert!(matches!(update, working::BoundUpdate::Updated));
    assert!(run_scc_rule(&prob, &mut ws, &mut state, CAP).1 > 0);
    assert_eq!(run_scc_rule(&prob, &mut ws, &mut state, CAP), (false, 0));

    // A pass cut short by its frame settles nothing.
    state.as_mut().unwrap().implications.retain_with(|_| true);
    assert!(run_scc_rule(&prob, &mut ws, &mut state, 1).1 > 0);
    assert!(state.as_ref().unwrap().scc_settled.is_none());
    assert!(run_scc_rule(&prob, &mut ws, &mut state, CAP).1 > 0);
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(256))]

    /// Whenever the stamp allows a skip, an ungated pass changes nothing either.
    #[test]
    fn settled_implication_tables_leave_an_ungated_scc_pass_nothing_to_do(
        pairs in prop::collection::vec((0_usize..8, 0_usize..8, any::<bool>(), 0_u8..3), 0..12),
        packs in prop::collection::vec((prop::collection::btree_set(0_usize..8, 3..6), any::<bool>()), 0..3),
        extra in prop::collection::vec((0_usize..8, any::<bool>(), 0_usize..8, any::<bool>()), 0..6),
        refusing in any::<bool>(),
    ) {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let xs: Vec<_> = (0..8).map(|_| b.add_binary().unwrap()).collect();
        let x = |i: usize| xs.get(i).copied().unwrap();
        for (i, j, opposite, kind) in pairs {
            if i == j {
                continue;
            }
            let range = match kind {
                0 => domain::Range::AtMost(i64::from(!opposite)),
                1 => domain::Range::AtLeast(i64::from(!opposite)),
                _ => domain::Range::Equal(i64::from(!opposite)),
            };
            let terms = vec![(x(i), 1), (x(j), if opposite { -1 } else { 1 })];
            b.add_linear_domain(terms, range, tag).unwrap();
        }
        for (members, exact) in packs {
            let range = if exact { domain::Range::Equal(1) } else { domain::Range::AtMost(1) };
            b.add_linear_domain(members.into_iter().map(|i| (x(i), 1)).collect(), range, tag).unwrap();
        }
        b.objective(vec![(x(0), 1)]).unwrap();
        let prob = b.build().unwrap();
        let acceptance = if refusing { space::Acceptance::Refusing } else { space::Acceptance::Every };

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let Ok(mut analysis) = clique::run(&mut ws, acceptance, None, &mut clk) else {
            return Ok(());
        };
        for round in 0..2 {
            if round == 1 {
                for &(i, vi, j, vj) in &extra {
                    if i != j {
                        analysis.implications.insert(binary_edge((x(i), vi), (x(j), vj)));
                    }
                }
                if clique::settle_scc(&mut ws, &mut analysis, acceptance, None, &mut clk).is_err() {
                    return Ok(());
                }
            }
            if analysis.scc_settled
                == Some(scc::SettledRevision::current(
                    &ws,
                    &analysis.implications,
                    acceptance,
                ))
            {
                let records = ws.log.records.clone();
                let ungated = scc::harvest_implication_scc(
                    &mut ws,
                    &analysis.implications,
                    acceptance,
                    None,
                    &mut clk,
                );
                prop_assert!(matches!(ungated, Ok(false)));
                prop_assert_eq!(&ws.log.records, &records);
            } else {
                prop_assert_eq!(round, 0, "a finished pass must settle its table");
            }
        }
    }
}

#[test]
fn settle_scc_reruns_when_acceptance_allows_equivalences() {
    let mut b = problem::builder::Builder::new();
    let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    let x = b.add_binary().unwrap();
    let y = b.add_binary().unwrap();
    b.add_linear_domain(vec![(x, 1), (y, -1)], domain::Range::Equal(0), tag)
        .unwrap();
    b.objective(vec![(x, 1), (y, 2)]).unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
    let mut analysis = clique::run(&mut ws, space::Acceptance::Refusing, None, &mut clk).unwrap();
    analysis
        .implications
        .insert(binary_edge((x, true), (y, true)));
    analysis
        .implications
        .insert(binary_edge((y, true), (x, true)));

    let refused = clique::settle_scc(
        &mut ws,
        &mut analysis,
        space::Acceptance::Refusing,
        None,
        &mut clk,
    )
    .unwrap();
    assert!(!refused);
    assert!(analysis.scc_settled.is_some());

    let allowed = clique::settle_scc(
        &mut ws,
        &mut analysis,
        space::Acceptance::Every,
        None,
        &mut clk,
    )
    .unwrap();
    assert!(allowed, "switching from Refusing to Every must rerun SCC");
}

#[test]
fn knapsack_star_budget_keeps_primary_plain_and_preserves_budget_for_small_row() {
    let mut raw = Vec::new();
    let mut index = clique::cover_index::CoverIndex::default();
    let mut clk = test_clock();
    let mut budget = 2_usize;

    // Large row needs 3 stars (> budget=2): emits only its primary clique (family: None)
    // and leaves `budget` untouched.
    let big = [(0_u32, 6_i64), (1, 5), (2, 2), (3, 2), (4, 2)];
    let mut sink = super::extract_cards::CliqueSink {
        raw: &mut raw,
        index: &mut index,
        star_budget: &mut budget,
    };
    super::extract_cards::emit_knapsack_cliques(
        &big,
        7,
        super::extract_cards::KnapsackRowMeta {
            orig_id: Some(problem::constraint::Id::new(0)),
            linear_row_idx: 0,
            flip_polarity: false,
        },
        &mut sink,
        None,
        &mut clk,
    );
    assert_eq!(sink.raw.len(), 1);
    assert!(sink.raw.first().is_some_and(|c| c.family.is_none()));
    assert_eq!(*sink.star_budget, 2);
    assert!(sink.index.families.is_empty());

    // Compact row needs 1 star (<= budget=2): emits primary + star and registers its family.
    sink.raw.clear();
    let small = [(5_u32, 6_i64), (6, 5), (7, 2)];
    super::extract_cards::emit_knapsack_cliques(
        &small,
        7,
        super::extract_cards::KnapsackRowMeta {
            orig_id: Some(problem::constraint::Id::new(1)),
            linear_row_idx: 1,
            flip_polarity: false,
        },
        &mut sink,
        None,
        &mut clk,
    );
    assert_eq!(sink.raw.len(), 2);
    assert_eq!(*sink.star_budget, 1);
    assert_eq!(sink.index.families.len(), 1);
    assert!(sink.raw.iter().all(|c| c.family.is_some()));
}
