#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Integration and property-based tests for `milp-cuts` across all nine exact separator
//! families, eviction-safe proof archiving, persistent `CutPool` `Validity` management,
//! cross-node persistent `CutScheduler` synchronization, and cooperative `AtomicBool`
//! cancellation.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use proptest::prelude::*;

use milp_core::model::{builder, column, level, problem, row};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain, row_origin};
use milp_cuts::{cut, exact, pool, round, scheduler, separate, settings};
use milp_exact::number;
use milp_lp::node::view;
use milp_lp::{node, solver, structure};

fn build_problem_and_lp(
    build_fn: impl FnOnce(&mut builder::Builder) -> Vec<column::Id>,
) -> (
    Arc<problem::MipProblem>,
    Vec<column::Id>,
    node::NodeLp,
    clock::WorkClock,
) {
    let mut pb = builder::Builder::new();
    let cols = build_fn(&mut pb);
    let problem = Arc::new(pb.build());
    let mut lp = node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let _ = lp
        .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();

    (problem, cols, lp, clk)
}

fn check_cut_on_points(cut_val: &cut::Cut, points: &[Vec<i128>]) {
    for pt in points {
        assert!(
            cut_val.satisfies_exact(pt),
            "cut {:?} <= {} violated feasible point {:?}",
            cut_val.terms(),
            cut_val.upper(),
            pt
        );
        let rat_pt: Vec<number::Rational> =
            pt.iter().copied().map(number::Rational::from).collect();
        assert!(
            cut_val.satisfies_rational(&rat_pt),
            "cut {:?} <= {} failed rational satisfaction on {:?}",
            cut_val.terms(),
            cut_val.upper(),
            pt
        );
    }
}

fn run_single_family(
    slot: cut::SeparatorSlot,
    problem: &problem::MipProblem,
    lp: &mut node::NodeLp,
    stores: &structure::Structure,
    scope: validity::Validity,
    budget: u64,
    cancel: Option<&AtomicBool>,
) -> separate::SeparationResult {
    let col_sides = exact::read_col_bound_sides(lp);
    let row_sides = exact::read_row_bound_sides(lp);
    let point = lp.iterate().unwrap().col_values();
    let bases = separate::collect_base_inequalities(problem, &row_sides, scope);
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(problem, stores),
        separate::RelaxationState::new(&col_sides, &row_sides, &point),
        separate::SeparationScope::root(scope, level::Id::new(0)),
    )
    .with_budget(budget)
    .with_cancel(cancel);

    separate::run_separator(slot, lp, &env, &bases)
}

#[test]
fn separates_all_nine_exact_families() {
    // 1. Knapsack: 2*x0 + 2*x1 + 2*x2 <= 3, min -3*x0 - 2*x1 - x2 (LP: x=(1, 0.5, 0)).
    {
        let (prob, _, mut lp, _) = build_problem_and_lp(|pb| {
            let x0 = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            let x1 = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            let x2 = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(x0, 2), (x1, 2), (x2, 2)],
                3,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
            let obj = pb.objective(vec![(x0, -3), (x1, -2), (x2, -1)]).unwrap();
            pb.level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            vec![x0, x1, x2]
        });
        let stores = structure::Structure::new();
        let res = run_single_family(
            cut::SeparatorSlot::Knapsack,
            &prob,
            &mut lp,
            &stores,
            prob.validity(),
            10_000,
            None,
        );
        assert_eq!(res.status, separate::SeparationStatus::Completed);
        assert!(!res.cuts.is_empty(), "expected Knapsack cover cut");
        for c in &res.cuts {
            assert_eq!(c.separator(), cut::SeparatorSlot::Knapsack);
            assert_eq!(c.family(), row_origin::CutFamily::Knapsack);
            check_cut_on_points(
                c,
                &[vec![0, 0, 0], vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1]],
            );
        }
    }

    // 2. MIR: 3*x + 2*y <= 5 with x integer in [0, 3], y integer in [0, 1], LP at fractional.
    {
        let (prob, _, mut lp, _) = build_problem_and_lp(|pb| {
            let x = pb
                .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
                .unwrap();
            let y = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(x, 2), (y, 2)],
                3,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
            let obj = pb.objective(vec![(x, -3), (y, -2)]).unwrap();
            pb.level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            vec![x, y]
        });
        let stores = structure::Structure::new();
        let res = run_single_family(
            cut::SeparatorSlot::Mir,
            &prob,
            &mut lp,
            &stores,
            prob.validity(),
            10_000,
            None,
        );
        assert!(!res.cuts.is_empty(), "expected MIR cut");
        for c in &res.cuts {
            assert_eq!(c.separator(), cut::SeparatorSlot::Mir);
            assert_eq!(c.family(), row_origin::CutFamily::Mir);
            check_cut_on_points(c, &[vec![0, 0], vec![1, 0], vec![0, 1]]);
        }
    }

    // 3. Clique (conflict graph + odd cycle): 3 binary variables with pairwise conflicts => x0+x1+x2 <= 1.
    {
        let (prob, cols, mut lp, _) = build_problem_and_lp(|pb| {
            let x0 = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            let x1 = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            let x2 = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(x0, 1), (x1, 1)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(x1, 1), (x2, 1)],
                1,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(x0, 1), (x2, 1)],
                1,
                row::Origin::Model(row::Tag::new(2)),
            ))
            .unwrap();
            let obj = pb.objective(vec![(x0, -1), (x1, -1), (x2, -1)]).unwrap();
            pb.level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            vec![x0, x1, x2]
        });
        let [c0, c1, c2] = *cols.as_slice() else {
            panic!("expected 3 columns");
        };
        let mut stores = structure::Structure::new();
        stores.cliques.insert(structure::graph::CliqueRecord::new(
            vec![
                structure::graph::BinaryLiteral::new(
                    c0,
                    structure::graph::LiteralPolarity::Positive,
                ),
                structure::graph::BinaryLiteral::new(
                    c1,
                    structure::graph::LiteralPolarity::Positive,
                ),
            ],
            structure::graph::CliqueSense::AtMostOne,
            Some(row::Id::new(0)),
            prob.validity(),
        ));
        stores.cliques.insert(structure::graph::CliqueRecord::new(
            vec![
                structure::graph::BinaryLiteral::new(
                    c1,
                    structure::graph::LiteralPolarity::Positive,
                ),
                structure::graph::BinaryLiteral::new(
                    c2,
                    structure::graph::LiteralPolarity::Positive,
                ),
            ],
            structure::graph::CliqueSense::AtMostOne,
            Some(row::Id::new(1)),
            prob.validity(),
        ));
        stores.cliques.insert(structure::graph::CliqueRecord::new(
            vec![
                structure::graph::BinaryLiteral::new(
                    c0,
                    structure::graph::LiteralPolarity::Positive,
                ),
                structure::graph::BinaryLiteral::new(
                    c2,
                    structure::graph::LiteralPolarity::Positive,
                ),
            ],
            structure::graph::CliqueSense::AtMostOne,
            Some(row::Id::new(2)),
            prob.validity(),
        ));
        let res = run_single_family(
            cut::SeparatorSlot::Clique,
            &prob,
            &mut lp,
            &stores,
            prob.validity(),
            10_000,
            None,
        );
        assert!(!res.cuts.is_empty(), "expected Clique / odd-cycle cut");
        for c in &res.cuts {
            assert_eq!(c.separator(), cut::SeparatorSlot::Clique);
            assert_eq!(c.family(), row_origin::CutFamily::Clique);
            check_cut_on_points(
                c,
                &[vec![0, 0, 0], vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1]],
            );
        }

        // 4. ZeroHalf on the same triangle: (x0+x1<=1) + (x1+x2<=1) + (x0+x2<=1) => x0+x1+x2<=1!
        let zh_res = run_single_family(
            cut::SeparatorSlot::ZeroHalf,
            &prob,
            &mut lp,
            &stores,
            prob.validity(),
            10_000,
            None,
        );
        assert!(!zh_res.cuts.is_empty(), "expected ZeroHalf cut");
        for c in &zh_res.cuts {
            assert_eq!(c.separator(), cut::SeparatorSlot::ZeroHalf);
            assert_eq!(c.family(), row_origin::CutFamily::ZeroHalf);
            check_cut_on_points(
                c,
                &[vec![0, 0, 0], vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1]],
            );
        }
    }

    // 5. Flow cover: y0 + y1 <= 5 with y0 <= 3*z0, y1 <= 4*z1 (continuous y, binary z).
    {
        let (prob, cols, mut lp, _) = build_problem_and_lp(|pb| {
            let z0 = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            let z1 = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            let y0 = pb
                .add_column(column::Column::bounded(0, 3, column::Integrality::Continuous).unwrap())
                .unwrap();
            let y1 = pb
                .add_column(column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap())
                .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(y0, 1), (z0, -3)],
                0,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(y1, 1), (z1, -4)],
                0,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(y0, 1), (y1, 1)],
                5,
                row::Origin::Model(row::Tag::new(2)),
            ))
            .unwrap();
            let obj = pb
                .objective(vec![(z0, 10), (z1, 10), (y0, -10), (y1, -10)])
                .unwrap();
            pb.level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            vec![z0, z1, y0, y1]
        });
        let [z0_id, z1_id, y0_id, y1_id] = *cols.as_slice() else {
            panic!("expected 4 columns");
        };
        let mut stores = structure::Structure::new();
        stores.vubs.insert(structure::tables::VubEntry::new(
            y0_id,
            z0_id,
            3,
            0,
            prob.validity(),
        ));
        stores.vubs.insert(structure::tables::VubEntry::new(
            y1_id,
            z1_id,
            4,
            0,
            prob.validity(),
        ));

        let res = run_single_family(
            cut::SeparatorSlot::Flow,
            &prob,
            &mut lp,
            &stores,
            prob.validity(),
            10_000,
            None,
        );
        assert!(!res.cuts.is_empty(), "expected Flow cover cut");
        for c in &res.cuts {
            assert_eq!(c.separator(), cut::SeparatorSlot::Flow);
            assert_eq!(c.family(), row_origin::CutFamily::Flow);
            // Check all integer-binary vertices consistent with y0 <= 3*z0, y1 <= 4*z1, y0+y1 <= 5.
            check_cut_on_points(
                c,
                &[
                    vec![0, 0, 0, 0],
                    vec![1, 0, 3, 0],
                    vec![0, 1, 0, 4],
                    vec![1, 1, 3, 2],
                    vec![1, 1, 1, 4],
                ],
            );
        }
    }

    // 6. StrongCg: 3*x0 + 3*x1 + 3*x2 <= 7 with integer x in [0, 2] => LP gives (2, 1/3, 0),
    // Strong CG (d = 3, r = 1, k = 2) yields x0 + x1 + x2 <= 2.
    {
        let (prob, _, mut lp, _) = build_problem_and_lp(|pb| {
            let x0 = pb
                .add_column(column::Column::bounded(0, 2, column::Integrality::Integer).unwrap())
                .unwrap();
            let x1 = pb
                .add_column(column::Column::bounded(0, 2, column::Integrality::Integer).unwrap())
                .unwrap();
            let x2 = pb
                .add_column(column::Column::bounded(0, 2, column::Integrality::Integer).unwrap())
                .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(x0, 3), (x1, 3), (x2, 3)],
                7,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
            let obj = pb.objective(vec![(x0, -5), (x1, -4), (x2, -1)]).unwrap();
            pb.level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            vec![x0, x1, x2]
        });
        let stores = structure::Structure::new();
        let res = run_single_family(
            cut::SeparatorSlot::StrongCg,
            &prob,
            &mut lp,
            &stores,
            prob.validity(),
            10_000,
            None,
        );
        assert!(!res.cuts.is_empty(), "expected StrongCg cut");
        for c in &res.cuts {
            assert_eq!(c.separator(), cut::SeparatorSlot::StrongCg);
            assert_eq!(c.family(), row_origin::CutFamily::StrongCg);
            check_cut_on_points(
                c,
                &[
                    vec![0, 0, 0],
                    vec![2, 0, 0],
                    vec![1, 1, 0],
                    vec![0, 2, 0],
                    vec![1, 0, 1],
                ],
            );
        }

        // 7. Gomory on the same tableau (x1 is basic at 0.5)!
        let gmi = run_single_family(
            cut::SeparatorSlot::Gomory,
            &prob,
            &mut lp,
            &stores,
            prob.validity(),
            10_000,
            None,
        );
        assert!(!gmi.cuts.is_empty(), "expected Gomory GMI cut");
        for c in &gmi.cuts {
            assert_eq!(c.separator(), cut::SeparatorSlot::Gomory);
            assert_eq!(c.family(), row_origin::CutFamily::Gomory);
            check_cut_on_points(
                c,
                &[
                    vec![0, 0, 0],
                    vec![2, 0, 0],
                    vec![1, 1, 0],
                    vec![0, 2, 0],
                    vec![1, 0, 1],
                ],
            );
        }

        // 9. Cglp disjunctive split cut on Balas diamond: x in {0, 1}, y in [0, 2],
        // 2x + y <= 2 and -2x + y <= 0 => LP optimum (0.5, 1.0), disjunctive cut y <= 0!
        {
            let (dprob, _, mut dlp, _) = build_problem_and_lp(|pb| {
                let x = pb
                    .add_column(
                        column::Column::bounded(0, 1, column::Integrality::Integer).unwrap(),
                    )
                    .unwrap();
                let y = pb
                    .add_column(
                        column::Column::bounded(0, 2, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();
                pb.add_row(row::Row::at_most(
                    vec![(x, 2), (y, 1)],
                    2,
                    row::Origin::Model(row::Tag::new(0)),
                ))
                .unwrap();
                pb.add_row(row::Row::at_most(
                    vec![(x, -2), (y, 1)],
                    0,
                    row::Origin::Model(row::Tag::new(1)),
                ))
                .unwrap();
                let obj = pb.objective(vec![(y, -1)]).unwrap();
                pb.level(level::Level::new(
                    obj,
                    0,
                    None,
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
                vec![x, y]
            });
            let dstores = structure::Structure::new();
            let cglp = run_single_family(
                cut::SeparatorSlot::Cglp,
                &dprob,
                &mut dlp,
                &dstores,
                dprob.validity(),
                100_000,
                None,
            );
            assert!(!cglp.cuts.is_empty(), "expected Cglp disjunctive cut");
            for c in &cglp.cuts {
                assert_eq!(c.separator(), cut::SeparatorSlot::Cglp);
                assert!(
                    c.proof().as_split().is_some(),
                    "Cglp cut must carry SplitProof metadata"
                );
                check_cut_on_points(c, &[vec![0, 0], vec![1, 0]]);
            }
        }
    }

    // 8. Implied: x <= 5*z with LP having x = 3, z = 0.2 (without the explicit row in LP or held).
    {
        let (prob, cols, mut lp, _) = build_problem_and_lp(|pb| {
            let z = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            let x = pb
                .add_column(column::Column::bounded(0, 5, column::Integrality::Continuous).unwrap())
                .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(x, 1), (z, 1)],
                5,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
            let obj = pb.objective(vec![(x, -1), (z, 10)]).unwrap();
            pb.level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            vec![z, x]
        });
        let [z_id, x_id] = *cols.as_slice() else {
            panic!("expected 2 columns");
        };
        let mut stores = structure::Structure::new();
        stores
            .implications
            .insert(structure::graph::ImplicationRecord::new(
                z_id,
                Some(structure::graph::BoundImplication::new(
                    x_id,
                    domain::Side::Upper,
                    0,
                )),
                None,
                None,
                prob.validity(),
            ));
        let res = run_single_family(
            cut::SeparatorSlot::Implied,
            &prob,
            &mut lp,
            &stores,
            prob.validity(),
            10_000,
            None,
        );
        assert!(!res.cuts.is_empty(), "expected Implied cut");
        for c in &res.cuts {
            assert_eq!(c.separator(), cut::SeparatorSlot::Implied);
            assert_eq!(c.family(), row_origin::CutFamily::Implied);
            check_cut_on_points(c, &[vec![0, 0], vec![1, 0], vec![1, 4]]);
        }
    }
}

#[test]
fn cut_pool_preserves_proofs_after_eviction_and_filters_validity() {
    let mut pb = builder::Builder::new();
    let x = pb
        .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
        .unwrap();
    let y = pb
        .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
        .unwrap();
    pb.add_row(row::Row::at_most(
        vec![(x, 2), (y, 2)],
        3,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    let obj0 = pb.objective(vec![(x, -3), (y, -2)]).unwrap();
    let obj1 = pb.objective(vec![(x, -1), (y, -4)]).unwrap();
    pb.level(level::Level::new(
        obj0,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let l1_id = pb
        .level(level::Level::new(
            obj1,
            1,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let problem = Arc::new(pb.build());
    let l0_id = level::Id::new(0);
    let _ = l1_id;

    let mut cut_pool = pool::CutPool::new();
    let global_proof = cut::CutProof::combined(
        problem.validity(),
        cut::CombinedProof::new(
            vec![(
                cut::RowPremise::problem(row::Id::new(0), domain::Side::Upper, 1, 3),
                1,
            )],
            Vec::new(),
            2,
            cut::RoundMode::IntegerRounded,
        ),
    );
    let global_cut = cut::Cut::new(
        vec![(x, 1), (y, 1)],
        1,
        cut::SeparatorSlot::Knapsack,
        global_proof.clone(),
    )
    .unwrap();

    let level0_only = level::View::new(l0_id, level::Position::Earlier).at_cutoff();
    let level0_cut = cut::Cut::new(
        vec![(x, 1)],
        1,
        cut::SeparatorSlot::Mir,
        cut::CutProof::combined(
            level0_only,
            cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
        ),
    )
    .unwrap();

    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let lin1 = space_node::Lineage::root(n1);
    let lin2 = space_node::Lineage::root(n2);

    let local_cut = cut::Cut::new(
        vec![(y, 1)],
        0,
        cut::SeparatorSlot::Implied,
        cut::CutProof::combined(
            validity::Validity::below(n1),
            cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
        ),
    )
    .unwrap();

    let r_global = cut_pool.commit_cut(global_cut, None, 0).unwrap();
    let r_level0 = cut_pool.commit_cut(level0_cut, None, 0).unwrap();
    let r_local = cut_pool.commit_cut(local_cut, Some(&lin1), 0).unwrap();

    // Validity filtering across levels and subtrees:
    let at_l0_n1 = cut_pool.cuts_valid_at(l0_id, Some(&lin1));
    assert_eq!(at_l0_n1.len(), 3);
    let at_l0_n2 = cut_pool.cuts_valid_at(l0_id, Some(&lin2));
    assert_eq!(at_l0_n2.len(), 2);

    // Dropping level 0 removes the level-0-only cut when viewed from level 1 while archiving proof.
    let dropped = cut_pool.drop_level(l1_id);
    assert_eq!(dropped.len(), 1);
    assert!(cut_pool.proof(r_level0).is_some());

    // Evicting the global cut removes it from live records, yet its exact CutProof stays intact!
    let p_global = r_global.pool().unwrap();
    assert!(cut_pool.evict(p_global));
    assert!(cut_pool.get(p_global).is_none());
    assert_eq!(cut_pool.evicted_count(), 2);
    assert_eq!(cut_pool.proof(r_global), Some(&global_proof));
    assert!(cut_pool.proof(r_local).is_some());
}

#[test]
fn cut_scheduler_persists_across_nodes_and_merges_workers_deterministically() {
    let mut sched = scheduler::CutScheduler::new(100);
    sched.observe_separation(scheduler::SeparationObservation::new(
        cut::SeparatorSlot::Knapsack,
        40,
        3,
        2,
        750,
    ));
    sched.finish_round(scheduler::RoundOutcomeSummary::new(
        50,
        1.5,
        3.0,
        scheduler::GridStep::Stepped,
    ));

    // Entering a TreeNode must preserve accumulated statistics rather than wiping per-node.
    sched.enter_node(scheduler::ContextMode::TreeNode);
    sched.observe_separation(scheduler::SeparationObservation::new(
        cut::SeparatorSlot::Mir,
        30,
        2,
        1,
        500,
    ));
    sched.finish_round(scheduler::RoundOutcomeSummary::new(
        25,
        0.5,
        2.0,
        scheduler::GridStep::None,
    ));

    let epoch = sched.epoch_stats();
    assert_eq!(epoch.nodes_visited, 2);
    assert_eq!(epoch.rounds_completed, 2);
    assert_eq!(epoch.total_generated, 5);
    assert_eq!(epoch.total_applied, 3);
    assert_eq!(
        sched
            .family_stats(cut::SeparatorSlot::Knapsack)
            .cuts_applied(),
        2
    );
    assert_eq!(
        sched.family_stats(cut::SeparatorSlot::Mir).cuts_applied(),
        1
    );

    // Parallel worker delta merge must be completely invariant to snapshot slice order.
    let mut w0 = scheduler::CutScheduler::new(10);
    w0.observe_separation(scheduler::SeparationObservation::new(
        cut::SeparatorSlot::Gomory,
        20,
        4,
        2,
        900,
    ));
    w0.finish_round(scheduler::RoundOutcomeSummary::new(
        30,
        0.8,
        2.0,
        scheduler::GridStep::None,
    ));
    let snap0 = w0.take_worker_snapshot(clock::WorkerId::new(1));

    let mut w1 = scheduler::CutScheduler::new(10);
    w1.observe_separation(scheduler::SeparationObservation::new(
        cut::SeparatorSlot::Clique,
        15,
        2,
        1,
        400,
    ));
    w1.finish_round(scheduler::RoundOutcomeSummary::new(
        18,
        0.3,
        1.5,
        scheduler::GridStep::Stepped,
    ));
    let snap1 = w1.take_worker_snapshot(clock::WorkerId::new(2));

    let forward = sched.clone().with_merged_workers(&[snap0, snap1]);
    let reversed = sched.clone().with_merged_workers(&[snap1, snap0]);
    assert_eq!(forward.epoch_stats(), reversed.epoch_stats());
    assert_eq!(forward.all_family_stats(), reversed.all_family_stats());
}

#[test]
fn cglp_and_cut_round_respect_cooperative_atomic_bool_cancellation() {
    let (prob, _, mut lp, mut clk) = build_problem_and_lp(|pb| {
        let x0 = pb
            .add_column(column::Column::bounded(0, 2, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = pb
            .add_column(column::Column::bounded(0, 2, column::Integrality::Integer).unwrap())
            .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x0, 2), (x1, 2)],
            3,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = pb.objective(vec![(x0, -3), (x1, -2)]).unwrap();
        pb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        vec![x0, x1]
    });

    let cancel = AtomicBool::new(true);
    let stores = structure::Structure::new();
    let cglp_res = run_single_family(
        cut::SeparatorSlot::Cglp,
        &prob,
        &mut lp,
        &stores,
        prob.validity(),
        100_000,
        Some(&cancel),
    );
    assert_eq!(cglp_res.status, separate::SeparationStatus::Cancelled);

    let mut cut_pool = pool::CutPool::new();
    let mut cut_sched = scheduler::CutScheduler::new(16);
    let outcome = round::CutRound::new()
        .run(
            &mut lp,
            &mut cut_pool,
            &mut cut_sched,
            &mut clk,
            round::RoundRequest::new(
                level::Id::new(0),
                prob.validity(),
                &stores,
                settings::CutSettings::new(),
            )
            .with_cancel(Some(&cancel)),
        )
        .unwrap();
    assert_eq!(outcome.stop, round::RoundStop::Cancelled);
    assert!(cancel.load(Ordering::Relaxed));
}

proptest! {
    #[test]
    fn separated_cuts_never_cut_off_feasible_integer_points(
        a0 in 2_i64..=9,
        a1 in 2_i64..=9,
        a2 in 2_i64..=9,
        rhs in 3_i64..=14,
        c0 in 2_i64..=10,
        c1 in 2_i64..=10,
        c2 in 1_i64..=8,
    ) {
        let mut feasible_points = Vec::new();
        for x0 in 0_i128..=1 {
            for x1 in 0_i128..=1 {
                for x2 in 0_i128..=1 {
                    let lhs = i128::from(a0) * x0 + i128::from(a1) * x1 + i128::from(a2) * x2;
                    if lhs <= i128::from(rhs) {
                        feasible_points.push(vec![x0, x1, x2]);
                    }
                }
            }
        }
        prop_assume!(!feasible_points.is_empty());

        let (prob, _, mut lp, mut clk) = build_problem_and_lp(|pb| {
            let x0 = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            let x1 = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            let x2 = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(x0, a0), (x1, a1), (x2, a2)],
                rhs,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
            let obj = pb.objective(vec![(x0, -c0), (x1, -c1), (x2, -c2)]).unwrap();
            pb.level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            vec![x0, x1, x2]
        });

        let mut cut_pool = pool::CutPool::new();
        let mut cut_sched = scheduler::CutScheduler::new(16);
        let stores = structure::Structure::new();
        let outcome = round::CutRound::new()
            .run(
                &mut lp,
                &mut cut_pool,
                &mut cut_sched,
                &mut clk,
                round::RoundRequest::new(
                    level::Id::new(0),
                    prob.validity(),
                    &stores,
                    settings::CutSettings::new(),
                ),
            )
            .unwrap();

        prop_assert_eq!(outcome.stop, round::RoundStop::Completed);
        for &rref in &outcome.applied_refs {
            if let Some(pref) = rref.pool()
                && let Some(rec) = cut_pool.get(pref)
            {
                check_cut_on_points(rec.cut(), &feasible_points);
                prop_assert!(cut_pool.proof(rref).is_some());
            }
        }
    }
}

#[test]
fn flow_relax_non_vub_negative_coeff_open_upper_uses_lower_bound() {
    // y0 <= 3*z0, y1 <= 4*z1, continuous non-VUB w in [2, +oo) (open upper side!).
    // Flow row: y0 + y1 - w <= 3 (so y0 + y1 <= 3 + w). At w = 2, y0 + y1 <= 5.
    // relax_non_vub sees a = -1 < 0 on w with open upper and finite lo = 2: must add |a| * lo = 2
    // to RHS -> y0 + y1 <= 5 (NOT subtract or drop to 3!).
    let (prob, cols, mut lp, _) = build_problem_and_lp(|pb| {
        let z0 = pb
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let z1 = pb
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let y0 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Continuous).unwrap())
            .unwrap();
        let y1 = pb
            .add_column(column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap())
            .unwrap();
        let w = pb
            .add_column(
                column::Column::sided(
                    column::Side::Finite(2),
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(y0, 1), (z0, -3)],
            0,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(y1, 1), (z1, -4)],
            0,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(y0, 1), (y1, 1), (w, -1)],
            3,
            row::Origin::Model(row::Tag::new(2)),
        ))
        .unwrap();
        let obj = pb
            .objective(vec![(z0, 10), (z1, 10), (y0, -10), (y1, -10), (w, 5)])
            .unwrap();
        pb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        vec![z0, z1, y0, y1, w]
    });
    let [z0_id, z1_id, y0_id, y1_id, _w_id] = *cols.as_slice() else {
        panic!("expected 5 columns");
    };
    let mut stores = structure::Structure::new();
    stores.vubs.insert(structure::tables::VubEntry::new(
        y0_id,
        z0_id,
        3,
        0,
        prob.validity(),
    ));
    stores.vubs.insert(structure::tables::VubEntry::new(
        y1_id,
        z1_id,
        4,
        0,
        prob.validity(),
    ));

    let res = run_single_family(
        cut::SeparatorSlot::Flow,
        &prob,
        &mut lp,
        &stores,
        prob.validity(),
        10_000,
        None,
    );
    // Any cut produced must hold at feasible points including (1, 1, 3, 2, 2) and (1, 1, 3, 4, 4).
    for c in &res.cuts {
        check_cut_on_points(
            c,
            &[
                vec![0, 0, 0, 0, 2],
                vec![1, 0, 3, 0, 2],
                vec![0, 1, 0, 4, 2],
                vec![1, 1, 3, 2, 2],
                vec![1, 1, 3, 4, 4],
            ],
        );
    }
}

#[test]
fn mir_and_flow_join_vub_validity_below_node() {
    let node_id = space_node::NodeId::new(0, 7);
    let node_lineage = space_node::Lineage::root(node_id);
    let node_validity = validity::Validity::below(node_id);

    // 1. Flow with node-local VUB validity: separated cut must carry Below(node_id).
    {
        let (prob, cols, mut lp, _) = build_problem_and_lp(|pb| {
            let z0 = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            let z1 = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            let y0 = pb
                .add_column(column::Column::bounded(0, 3, column::Integrality::Continuous).unwrap())
                .unwrap();
            let y1 = pb
                .add_column(column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap())
                .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(y0, 1), (z0, -3)],
                0,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(y1, 1), (z1, -4)],
                0,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(y0, 1), (y1, 1)],
                5,
                row::Origin::Model(row::Tag::new(2)),
            ))
            .unwrap();
            let obj = pb
                .objective(vec![(z0, 10), (z1, 10), (y0, -10), (y1, -10)])
                .unwrap();
            pb.level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            vec![z0, z1, y0, y1]
        });
        let [z0_id, z1_id, y0_id, y1_id] = *cols.as_slice() else {
            panic!("expected 4 columns");
        };
        let mut stores = structure::Structure::new();
        stores.vubs.insert(structure::tables::VubEntry::new(
            y0_id,
            z0_id,
            3,
            0,
            node_validity,
        ));
        stores.vubs.insert(structure::tables::VubEntry::new(
            y1_id,
            z1_id,
            4,
            0,
            prob.validity(),
        ));
        let col_sides = exact::read_col_bound_sides(&lp);
        let row_sides = exact::read_row_bound_sides(&lp);
        let point = lp.iterate().unwrap().col_values();
        let bases = separate::collect_base_inequalities(&prob, &row_sides, node_validity);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(node_validity, level::Id::new(0))
                .with_lineage(Some(&node_lineage)),
        )
        .with_budget(10_000);
        let flow_res = separate::run_separator(cut::SeparatorSlot::Flow, &mut lp, &env, &bases);
        assert!(!flow_res.cuts.is_empty());
        for c in &flow_res.cuts {
            assert_eq!(
                c.validity(),
                node_validity,
                "Flow cut substituting a node-local VUB must inherit Below(node) validity"
            );
        }

        // MIR using node-local VUB on continuous variable y must also inherit Below(node).
        let (mprob, mcols, mut mlp, _) = build_problem_and_lp(|pb| {
            let z = pb
                .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
                .unwrap();
            let y = pb
                .add_column(column::Column::bounded(0, 3, column::Integrality::Continuous).unwrap())
                .unwrap();
            let s = pb
                .add_column(column::Column::bounded(0, 2, column::Integrality::Integer).unwrap())
                .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(s, 2), (y, 1)],
                3,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
            pb.add_row(row::Row::at_most(
                vec![(y, 1), (z, -3)],
                0,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
            let obj = pb.objective(vec![(s, -3), (y, -2), (z, 5)]).unwrap();
            pb.level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            vec![z, y, s]
        });
        let [mz, my, _ms] = *mcols.as_slice() else {
            panic!("expected 3 columns");
        };
        let mut mstores = structure::Structure::new();
        mstores.vubs.insert(structure::tables::VubEntry::new(
            my,
            mz,
            3,
            0,
            node_validity,
        ));
        let mcol_sides = exact::read_col_bound_sides(&mlp);
        let mrow_sides = exact::read_row_bound_sides(&mlp);
        let mpoint = mlp.iterate().unwrap().col_values();
        let mbases = separate::collect_base_inequalities(&mprob, &mrow_sides, node_validity);
        let menv = separate::SeparationEnv::new(
            separate::ModelContext::new(&mprob, &mstores),
            separate::RelaxationState::new(&mcol_sides, &mrow_sides, &mpoint),
            separate::SeparationScope::root(node_validity, level::Id::new(0))
                .with_lineage(Some(&node_lineage)),
        )
        .with_budget(10_000);
        let mir_res = separate::run_separator(cut::SeparatorSlot::Mir, &mut mlp, &menv, &mbases);
        for c in &mir_res.cuts {
            let uses_vub_col = c.terms().iter().any(|&(col, _)| col == mz);
            if uses_vub_col {
                assert_eq!(c.validity(), node_validity);
            }
        }
    }
}

#[test]
fn node_lp_holdout_preserves_slot_alignment_and_authority() {
    let mut pb = builder::Builder::new();
    let x0 = pb
        .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
        .unwrap();
    let x1 = pb
        .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
        .unwrap();
    pb.add_row(row::Row::at_most(
        vec![(x0, 1), (x1, 1)],
        i64::MAX / 2,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    pb.add_row(row::Row::at_most(
        vec![(x0, 1), (x1, -1)],
        1,
        row::Origin::Model(row::Tag::new(1)),
    ))
    .unwrap();
    let obj = pb.objective(vec![(x0, -1), (x1, -1)]).unwrap();
    pb.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let prob = Arc::new(pb.build());
    let mut lp = node::NodeLp::with_holdouts(
        Arc::clone(&prob),
        &[row::Id::new(0)],
        solver::LpOptions::default(),
    )
    .unwrap();
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let _ = lp
        .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();

    let sides = exact::read_row_bound_sides(&lp);
    assert_eq!(sides.len(), prob.rows().len());
    // Held Row 0 (clamped beyond BOUND_LIMIT) stays in vub_holds with Steering authority on both sides.
    assert!(lp.vub_holds().held_row(row::Id::new(0)).is_some());
    let row0 = sides.first().unwrap();
    assert_eq!(row0.lower, view::SideAuthority::Steering);
    assert_eq!(row0.upper, view::SideAuthority::Steering);
    // Active Row 1 remains aligned at index 1 and keeps Exact upper authority.
    assert_eq!(sides.get(1).unwrap().upper, view::SideAuthority::Exact);
}

#[test]
fn cglp_and_gomory_respect_origin_level_validity() {
    let (prob, _cols, mut lp, _) = build_problem_and_lp(|pb| {
        let x = pb
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = pb
            .add_column(column::Column::bounded(0, 2, column::Integrality::Continuous).unwrap())
            .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x, 2), (y, 1)],
            2,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        // Level 0 origin row: valid only after level 0 (`Validity::After(level 0)`).
        pb.add_row(row::Row::at_most(
            vec![(x, -2), (y, 1)],
            0,
            row::Origin::Level(level::Id::new(0)),
        ))
        .unwrap();
        let obj0 = pb.objective(vec![(x, 1)]).unwrap();
        pb.level(level::Level::new(
            obj0,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Earlier,
        ))
        .unwrap();
        let obj1 = pb.objective(vec![(y, -1)]).unwrap();
        pb.level(level::Level::new(
            obj1,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        vec![x, y]
    });
    lp.activate_objective(prob.objectives().levels().nth(1).unwrap().1.objective())
        .unwrap();
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let _ = lp
        .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();

    let col_sides = exact::read_col_bound_sides(&lp);
    let row_sides = exact::read_row_bound_sides(&lp);
    let point = lp.iterate().unwrap().col_values();
    let stores = structure::Structure::new();
    let scope = level::View::new(level::Id::new(0), level::Position::Earlier).after();
    let bases = separate::collect_base_inequalities(&prob, &row_sides, scope);
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &stores),
        separate::RelaxationState::new(&col_sides, &row_sides, &point),
        separate::SeparationScope::root(prob.validity(), level::Id::new(1)),
    )
    .with_budget(100_000);

    let cglp = separate::run_separator(cut::SeparatorSlot::Cglp, &mut lp, &env, &bases);
    assert!(
        !cglp.cuts.is_empty(),
        "expected CGLP cut using Origin::Level row"
    );
    for c in &cglp.cuts {
        assert_ne!(
            c.validity().reach(),
            validity::Reach::AllLevels,
            "CGLP cut using Origin::Level row must not be labeled AllLevels"
        );
    }

    let gmi = separate::run_separator(cut::SeparatorSlot::Gomory, &mut lp, &env, &bases);
    for c in &gmi.cuts {
        assert_ne!(
            c.validity().reach(),
            validity::Reach::AllLevels,
            "Gomory cut using Origin::Level row must not be labeled AllLevels"
        );
    }
}

#[test]
fn cut_round_reactivates_deactivated_reoffered_pool_cuts() {
    let (prob, cols, mut lp, mut clk) = build_problem_and_lp(|pb| {
        let x0 = pb
            .add_column(column::Column::bounded(0, 2, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = pb
            .add_column(column::Column::bounded(0, 2, column::Integrality::Integer).unwrap())
            .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x0, 1), (x1, 1)],
            4,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = pb.objective(vec![(x0, 1), (x1, 1)]).unwrap();
        pb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        vec![x0, x1]
    });
    let lvl = prob.objectives().levels().next().unwrap().0;
    let x0 = *cols.first().unwrap();
    let x1 = *cols.get(1).unwrap();

    let _ = lp
        .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();

    let deriv = exact::Derivation::new([(x0, 1), (x1, 1)], 2).unwrap();
    let sides = exact::read_col_bound_sides(&lp);
    let slack_cut = deriv
        .into_cut(
            cut::SeparatorSlot::Mir,
            &prob,
            &sides,
            cut::CutProof::combined(
                prob.validity(),
                cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
            ),
        )
        .unwrap();
    let mut pool = pool::CutPool::new();
    let rref = pool.commit_cut(slack_cut.clone(), None, 0).unwrap();
    let append = lp
        .append_cut(
            slack_cut.terms(),
            slack_cut.upper(),
            slack_cut.validity(),
            rref,
        )
        .unwrap();
    pool.settle_append(rref, append, pool::StickyMode::Freeable);

    // At (0, 0), `x0 + x1 <= 2` is strictly slack, so `settle_post_resolve` parks & deactivates it.
    let _ = lp
        .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    let mut sched = scheduler::CutScheduler::new(64);
    let driver = round::CutRound::new();
    let mut purge = settings::PurgeConfig::new();
    purge.lp_age = Some(settings::Age::new(0));
    purge.reoffer = settings::ReofferMode::On;
    let parked = driver
        .settle_post_resolve(
            &mut lp,
            &mut pool,
            &mut sched,
            &[],
            purge,
            scheduler::RoundOutcomeSummary::new(10, 0.0, 1.0, scheduler::GridStep::None),
        )
        .unwrap();
    assert_eq!(parked, 1);
    assert_eq!(lp.is_cut_deactivated(rref), Some(true));

    // Move relaxation iterate to (2, 1) so the pooled cut becomes violated and gets re-offered.
    lp.tighten(x0, domain::Side::Lower, 2).unwrap();
    lp.tighten(x1, domain::Side::Lower, 1).unwrap();
    let _ = lp
        .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();

    let stores = structure::Structure::new();
    let round_out = driver
        .run(
            &mut lp,
            &mut pool,
            &mut sched,
            &mut clk,
            round::RoundRequest::new(
                lvl,
                prob.validity(),
                &stores,
                settings::CutSettings::standard(),
            ),
        )
        .unwrap();

    assert!(pool.counts().reoffered >= 1);
    assert!(round_out.applied_refs.contains(&rref));
    assert_eq!(lp.is_cut_deactivated(rref), Some(false));
}

#[test]
fn cut_pool_overlay_shares_base_and_tracks_local_deactivations() {
    let (prob, cols, mut lp, mut clk) = build_problem_and_lp(|pb| {
        let x0 = pb
            .add_column(column::Column::bounded(0, 2, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = pb
            .add_column(column::Column::bounded(0, 2, column::Integrality::Integer).unwrap())
            .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x0, 1), (x1, 1)],
            4,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = pb.objective(vec![(x0, 1), (x1, 1)]).unwrap();
        pb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        vec![x0, x1]
    });
    let x0 = *cols.first().unwrap();
    let x1 = *cols.get(1).unwrap();
    let _ = lp
        .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    let sides = exact::read_col_bound_sides(&lp);

    let base_cut = exact::Derivation::new([(x0, 1), (x1, 1)], 2)
        .unwrap()
        .into_cut(
            cut::SeparatorSlot::Mir,
            &prob,
            &sides,
            cut::CutProof::combined(
                prob.validity(),
                cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
            ),
        )
        .unwrap();
    let mut base_pool = pool::CutPool::new();
    let base_ref = base_pool.commit_cut(base_cut.clone(), None, 0).unwrap();
    let append = lp
        .append_cut(
            base_cut.terms(),
            base_cut.upper(),
            base_cut.validity(),
            base_ref,
        )
        .unwrap();
    base_pool.settle_append(base_ref, append, pool::StickyMode::Freeable);
    let _ = lp
        .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();

    let base_arc = Arc::new(base_pool);
    let mut overlay = pool::CutPool::fork_overlay(Arc::clone(&base_arc));

    let extra_cut = exact::Derivation::new([(x0, 1)], 1)
        .unwrap()
        .into_cut(
            cut::SeparatorSlot::Knapsack,
            &prob,
            &sides,
            cut::CutProof::combined(
                prob.validity(),
                cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
            ),
        )
        .unwrap();
    let extra_ref = overlay.commit_cut(extra_cut, None, 1).unwrap();
    assert!(base_arc.get(extra_ref.pool().unwrap()).is_none());
    assert!(overlay.proof(base_ref).is_some());
    assert!(overlay.proof(extra_ref).is_some());

    let mut purge = settings::PurgeConfig::new();
    purge.lp_age = Some(settings::Age::new(0));
    let parked = overlay.age_and_deactivate(&mut lp, &[], purge).unwrap();
    assert_eq!(parked, vec![base_ref]);
    assert_eq!(overlay.parked_base_refs(), vec![base_ref]);
    assert!(
        base_arc
            .cuts_valid_at(prob.objectives().levels().next().unwrap().0, None)
            .iter()
            .any(|(r, _)| *r == base_ref)
    );
}

#[test]
fn selection_filters_high_dynamism_and_scores_objective_parallelism() {
    let mut pb = builder::Builder::new();
    let x = pb.add_column(column::Column::binary().unwrap()).unwrap();
    let y = pb.add_column(column::Column::binary().unwrap()).unwrap();
    let obj = pb.objective(vec![(x, -10)]).unwrap();
    let lvl = pb
        .level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let prob = pb.build();
    let bound_sides = vec![
        view::BoundSides::new(
            domain::Bounds::new(0, 1).unwrap(),
            view::SideAuthority::Exact,
            view::SideAuthority::Exact,
        );
        2
    ];
    let point = [0.8_f64, 0.8_f64];
    let proof = cut::CutProof::combined(
        prob.validity(),
        cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
    );
    let high_dyn = cut::Cut::new(
        vec![(x, 1), (y, 2_000_000_000)],
        1_000_000_000,
        cut::SeparatorSlot::Mir,
        proof.clone(),
    )
    .unwrap();
    let orth_to_obj =
        cut::Cut::new(vec![(y, 2)], 1, cut::SeparatorSlot::Mir, proof.clone()).unwrap();
    let aligned_with_obj =
        cut::Cut::new(vec![(x, 2)], 1, cut::SeparatorSlot::Knapsack, proof).unwrap();

    let mut cut_pool = pool::CutPool::new();
    let mut cfg = settings::CutSettings::standard();
    cfg.selection.score = settings::ScoreRule::Weighted(settings::ScoreWeights::new());
    cfg.selection.max_dynamism = Some(settings::Factor::new(1_000_000_000));
    cfg.selection.round_cap = settings::Count::new(1);
    let req = pool::SelectionRequest::new(
        &prob,
        &bound_sides,
        lvl,
        None,
        &point,
        vec![high_dyn, orth_to_obj, aligned_with_obj.clone()],
    )
    .with_config(cfg);
    let sel = cut_pool.select_and_commit(req);
    assert_eq!(sel.selected.len(), 1);
    assert_eq!(
        sel.selected.first().unwrap().1.terms(),
        aligned_with_obj.terms()
    );
}

#[test]
fn base_cache_matches_collect_base_inequalities() {
    let (prob, _, lp, _) = build_problem_and_lp(|pb| {
        let x0 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let x1 = pb.add_column(column::Column::binary().unwrap()).unwrap();
        pb.add_row(
            row::Row::between(
                vec![(x0, 2), (x1, 3)],
                1,
                4,
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap(),
        )
        .unwrap();
        let obj = pb.objective(vec![(x0, 1), (x1, 1)]).unwrap();
        pb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        vec![x0, x1]
    });
    let row_sides = exact::read_row_bound_sides(&lp);
    let cache = separate::BaseCache::from_problem(&prob);
    assert_eq!(
        cache.collect(&row_sides, prob.validity()),
        separate::collect_base_inequalities(&prob, &row_sides, prob.validity())
    );
}

#[test]
fn cut_scheduler_sync_from_coordinator_avoids_double_counting_on_merge() {
    let mut coord = scheduler::CutScheduler::new(100);
    coord.observe_separation(scheduler::SeparationObservation::new(
        cut::SeparatorSlot::Knapsack,
        50,
        4,
        2,
        1_000,
    ));
    coord.finish_round(scheduler::RoundOutcomeSummary::new(
        80,
        1.0,
        2.0,
        scheduler::GridStep::Stepped,
    ));

    let mut worker = scheduler::CutScheduler::new(100);
    worker.sync_from_coordinator(&coord);
    worker.enter_node(scheduler::ContextMode::TreeNode);
    worker.observe_separation(scheduler::SeparationObservation::new(
        cut::SeparatorSlot::Mir,
        30,
        2,
        1,
        500,
    ));
    worker.finish_round(scheduler::RoundOutcomeSummary::new(
        40,
        0.5,
        2.0,
        scheduler::GridStep::None,
    ));

    let snap = worker.take_worker_snapshot(clock::WorkerId::MAIN);
    coord.merge_workers(&[snap]);
    let stats = coord.epoch_stats();
    assert_eq!(stats.nodes_visited, 2);
    assert_eq!(stats.rounds_completed, 2);
    assert_eq!(stats.total_lp_work, 220);
    assert_eq!(stats.total_cut_work, 80);
}
