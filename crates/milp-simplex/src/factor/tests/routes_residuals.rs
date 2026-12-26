//! Tests for solve route agreement, hypersparsity scaling, kernel linearity, and residuals.

use milp_core::index::{self, Key as _};

use super::harness;
use crate::counter::delta;
use crate::factor::{self, route};
use crate::model::generator;
use crate::policy;
use crate::slot;
use crate::sparse::{self, scattered};

#[test]
fn generator_instances_are_available() {
    let generated = harness::Problem::generated();

    assert!(generated.len() >= 10);
    assert_eq!(generated.len(), generator::committed().len());
}

#[test]
fn residuals_on_generator_bases() {
    for (seed, problem) in (100_u64..).zip(harness::Problem::generated()) {
        let mut rng = harness::Rng(seed);
        let basic = problem.walk(&mut rng, problem.rows);
        let structurals = basic
            .iter()
            .filter(|&(_, var)| var.slot() < problem.structurals as usize)
            .count();
        assert!(
            structurals > 0,
            "{}: walk left the slack basis",
            problem.name
        );

        let mut factor = problem.factor();
        let mut copy = basic.clone();
        assert_eq!(
            factor.factorise(&mut copy, &problem.matrix).unwrap(),
            factor::Factorised::Complete
        );
        problem.assert_nonsingular(&mut factor, &basic, &mut rng);
    }
}

// Reached, swept sparse and swept dense, every solve gives the same bits.
#[test]
fn every_route_agrees_bitwise() {
    for (seed, problem) in (7_u64..).zip(harness::Problem::generated().into_iter().take(4)) {
        let mut rng = harness::Rng(seed);
        let mut basic = problem.walk(&mut rng, problem.rows);
        let mut factor = problem.factor();
        factor.factorise(&mut basic, &problem.matrix).unwrap();
        for _ in 0..problem.rows / 2 {
            let entering = problem.nonbasic(&mut rng, &basic);
            let mut alpha = scattered::Scattered::new(problem.rows);
            factor
                .ftran(
                    &problem.column(entering),
                    &mut alpha,
                    route::Purpose::Entering,
                )
                .unwrap();
            let entries: Vec<_> = alpha.entries().collect();
            let Some(leaving) = harness::Problem::leaving(&mut rng, &entries) else {
                continue;
            };
            *basic.get_mut(leaving).unwrap() = entering;
            if factor.update(leaving).unwrap().is_some() {
                factor.factorise(&mut basic, &problem.matrix).unwrap();
            }
        }
        let densities = [0.0, 0.2, 1.0];

        for _ in 0..20 {
            let rhs = problem.random_rows(&mut rng);
            let solved: Vec<Vec<u64>> = densities
                .iter()
                .map(|&density| {
                    let route = harness::forced_route(density, policy::Hypersparsity::On);
                    harness::bits(&problem.solve_with_route(&mut factor, &rhs, route))
                })
                .collect();
            assert!(
                solved.windows(2).all(|pair| pair.first() == pair.last()),
                "{}",
                problem.name
            );

            let rhs = problem.random_positions(&mut rng);
            let solved: Vec<Vec<u64>> = densities
                .iter()
                .map(|&density| {
                    let route = harness::forced_route(density, policy::Hypersparsity::On);
                    harness::bits(&problem.solve_transposed_with_route(&mut factor, &rhs, route))
                })
                .collect();
            assert!(
                solved.windows(2).all(|pair| pair.first() == pair.last()),
                "{}",
                problem.name
            );
        }
    }
}

// The same on right-hand sides holding a tenth to a third of the rows, after enough updates to
// leave a file of row etas: the walk through the rows the pattern holds (density 0.2) gives the
// bits of the reached route, of the sparse sweep over every pivot (density 0.2 with the
// hypersparse routes off) and of the dense sweep, and reads less than the sparse sweep.
#[test]
fn every_route_agrees_bitwise_on_denser_right_hand_sides() {
    let (mut walked, mut swept) = (0, 0);
    for (seed, problem) in (31_u64..).zip(harness::Problem::generated().into_iter().take(4)) {
        let mut rng = harness::Rng(seed);
        let mut basic = problem.walk(&mut rng, problem.rows);
        let mut factor = problem.factor();
        factor.factorise(&mut basic, &problem.matrix).unwrap();
        for _ in 0..problem.rows.min(60) {
            let entering = problem.nonbasic(&mut rng, &basic);
            let mut alpha = scattered::Scattered::new(problem.rows);
            factor
                .ftran(
                    &problem.column(entering),
                    &mut alpha,
                    route::Purpose::Entering,
                )
                .unwrap();
            let entries: Vec<_> = alpha.entries().collect();
            let Some(leaving) = harness::Problem::leaving(&mut rng, &entries) else {
                continue;
            };
            *basic.get_mut(leaving).unwrap() = entering;
            if factor.update(leaving).unwrap().is_some() {
                factor.factorise(&mut basic, &problem.matrix).unwrap();
            }
        }

        for share in [10, 3] {
            let mut rhs = scattered::Scattered::new(problem.rows);
            let mut dense = vec![0.0; problem.rows as usize];
            for _ in 0..problem.rows / share {
                let slot = rng.below(problem.rows);
                let value = rng.unit();
                rhs.add(slot::Row::from_slot(slot), value, scattered::Mode::Sparse)
                    .unwrap();
                *dense.get_mut(slot as usize).unwrap() += value;
            }
            rhs.tidy();

            for transposed in [false, true] {
                drop(factor.take_delta());
                let solved: Vec<(Vec<u64>, u64)> = [
                    (policy::Hypersparsity::On, 0.0),
                    (policy::Hypersparsity::On, 0.2),
                    (policy::Hypersparsity::Off, 0.2),
                    (policy::Hypersparsity::On, 1.0),
                ]
                .iter()
                .map(|&(hypersparsity, density)| {
                    let route = harness::forced_route(density, hypersparsity);
                    let values = if transposed {
                        problem.solve_transposed_with_route(&mut factor, &dense, route)
                    } else {
                        problem.solve_with_route(&mut factor, &rhs, route)
                    };
                    let touched = factor.take_delta().touched;
                    (
                        harness::bits(&values),
                        touched.linear.ftran + touched.linear.btran,
                    )
                })
                .collect();
                assert!(
                    solved
                        .windows(2)
                        .all(|pair| pair.first().unwrap().0 == pair.last().unwrap().0),
                    "{} share {share} transposed {transposed}",
                    problem.name
                );
                walked += solved.get(1).unwrap().1;
                swept += solved.get(2).unwrap().1;
            }
        }
    }
    assert!(walked < swept, "{walked} against {swept}");
}

// A sparse right-hand side reaches few pivots: the reached route, and the sweep that walks only
// the rows its pattern holds, touch fewer entries than a dense sweep over every pivot.
#[test]
fn reaching_and_walking_touch_less_than_sweeping_on_a_sparse_right_hand_side() {
    let problem = harness::Problem::generated().into_iter().last().unwrap();
    let mut rng = harness::Rng(11);
    let mut basic = problem.walk(&mut rng, problem.rows);
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();
    let rhs = problem.random_rows(&mut rng);
    drop(factor.take_delta());

    let mut touched = |density: f64| {
        let route = harness::forced_route(density, policy::Hypersparsity::On);
        problem.solve_with_route(&mut factor, &rhs, route);
        factor.take_delta().touched.linear.ftran
    };
    let reached = touched(0.0);
    let walked = touched(0.2);
    let swept = touched(1.0);

    assert!(reached < swept, "{reached} against {swept}");
    assert!(walked < swept, "{walked} against {swept}");
}

// Blocks of three rows, each holding a row singleton far below its column's largest entry: no
// threshold accepts it until the rest of its block is eliminated. Without parking, every
// elimination step rescanned every such row, so the scans grew with the square of the blocks.
fn rejected_singletons(blocks: u32) -> harness::Problem {
    let structurals = 3 * blocks;
    let lines = (0..structurals).map(|column| {
        let (block, within) = (column / 3, column % 3);
        let row = |offset: u32| slot::Row::from_slot(3 * block + offset);
        match within {
            0 => vec![(row(0), 1e-3), (row(1), 1.0), (row(2), 1.0)],
            1 => vec![(row(1), 1.0), (row(2), 2.0)],
            _ => vec![(row(1), 1.0), (row(2), 1.0)],
        }
    });

    harness::Problem {
        name: format!("rejected singletons x{blocks}"),
        rows: structurals,
        structurals,
        matrix: sparse::Lines::from_lines(lines),
        largest: 2.0,
    }
}

// Blocks of four rows, each with a rejected row that holds small entries in its own block's
// first column and in one column every block shares, whose large entries sit in a dense tail
// pivoted last. Each rejected row is tested against that long column's maximum, and each one
// pivoted takes an entry out of it, yet its maximum stays put: reading the column again for
// every test, or releasing every row parked in it on every such pivot, grows with the square of
// the blocks.
fn rejected_rows_sharing_a_column(blocks: u32) -> harness::Problem {
    const TAIL: u32 = 5;
    let shared = 4 * blocks;
    let tail = |offset: u32| slot::Row::from_slot(shared + offset);
    let dense =
        |column: u32| (0..TAIL).map(move |row| (tail(row), if row == column { 2.0 } else { 1.0 }));
    let lines = (0..shared + TAIL).map(|column| {
        let (block, within) = (column / 4, column % 4);
        let row = |offset: u32| slot::Row::from_slot(4 * block + offset);

        if column >= shared {
            let rejected = (0..blocks)
                .filter(|_| column == shared)
                .map(|block| (slot::Row::from_slot(4 * block), 1e-3));
            return rejected.chain(dense(column - shared)).collect::<Vec<_>>();
        }
        match within {
            0 => vec![(row(0), 1e-3), (row(1), 1.0), (row(2), 1.0), (row(3), 1.0)],
            _ => (1..4)
                .map(|offset| (row(offset), if offset == within { 2.0 } else { 1.0 }))
                .collect(),
        }
    });

    harness::Problem {
        name: format!("rejected rows sharing a column x{blocks}"),
        rows: shared + TAIL,
        structurals: shared + TAIL,
        matrix: sparse::Lines::from_lines(lines),
        largest: 2.0,
    }
}

#[test]
fn kernel_scans_grow_linearly_with_rows_its_threshold_rejects() {
    for build in [rejected_singletons, rejected_rows_sharing_a_column] {
        kernel_scans_grow_linearly(build);
    }
}

fn kernel_scans_grow_linearly(build: fn(u32) -> harness::Problem) {
    let scans = |blocks: u32| {
        let problem = build(blocks);
        let mut basic = index::Vec::new();
        for column in 0..problem.structurals {
            basic.push(problem.var(column));
        }
        let mut factor = problem.factor();
        factor.schedule.policy.raise();

        assert_eq!(
            factor.factorise(&mut basic, &problem.matrix).unwrap(),
            factor::Factorised::Complete
        );
        problem.assert_nonsingular(&mut factor, &basic, &mut harness::Rng(3));
        factor.take_delta().touched.linear.kernel
    };
    let small = scans(100);
    let large = scans(400);

    assert!(small > 0);
    assert!(
        large <= 5 * small,
        "{}: {small} scans for 100 blocks, {large} for 400",
        build(1).name
    );
}

// A raise for a test solve that missed lasts one factorisation; one for failed residuals or a
// pivot mismatch lasts the solve.
#[test]
fn a_raise_once_lasts_until_the_threshold_settles() {
    let mut factor = factor::Factor::new(
        1,
        1,
        policy::Hypersparsity::On,
        policy::RefactorTrigger::default(),
        policy::DenseBump::default(),
    );

    factor.raise_threshold_once();
    assert_eq!(factor.threshold(), policy::LU_THRESHOLDS[1]);
    factor.settle_threshold();
    assert_eq!(factor.threshold(), policy::LU_THRESHOLDS[0]);

    factor.raise_threshold();
    factor.raise_threshold_once();
    assert_eq!(factor.threshold(), policy::LU_THRESHOLDS[2]);
    factor.settle_threshold();
    assert_eq!(factor.threshold(), policy::LU_THRESHOLDS[1]);

    factor.begin();
    assert_eq!(factor.threshold(), policy::LU_THRESHOLDS[0]);
}

#[test]
fn factors_are_bit_identical_across_runs() {
    for (seed, problem) in (200_u64..).zip(harness::Problem::generated()) {
        let mut rng = harness::Rng(seed);
        let basic = problem.walk(&mut rng, problem.rows);
        let mut first = problem.factor();
        let mut second = problem.factor();
        let mut first_basic = basic.clone();
        let mut second_basic = basic.clone();

        first.factorise(&mut first_basic, &problem.matrix).unwrap();
        second
            .factorise(&mut second_basic, &problem.matrix)
            .unwrap();
        assert_eq!(first, second, "{}", problem.name);

        let mut again = second.clone();
        again.factorise(&mut second_basic, &problem.matrix).unwrap();
        assert_eq!(first.factors.upper, again.factors.upper, "{}", problem.name);
        assert_eq!(first.factors.lower, again.factors.lower, "{}", problem.name);

        for _ in 0..5 {
            let rhs = problem.random_rows(&mut rng);
            let a = problem.solve(&mut first, &rhs);
            let b = problem.solve(&mut second, &rhs);
            assert_eq!(harness::bits(&a), harness::bits(&b), "{}", problem.name);
        }
    }
}

#[test]
fn hypersparsity_route_scaling_ladder_preserves_bit_identical_ftran_and_btran() {
    for rows in [64_u32, 256, 1_024] {
        // Sparse lower-triangular-like block + dense tail so fill crosses hyper-sparse & dense regimes.
        let cols: Vec<Vec<(slot::Row, f64)>> = (0..rows)
            .map(|c| {
                let mut entries = vec![(slot::Row::from_slot(c), 8.0)];
                if c + 1 < rows {
                    entries.push((slot::Row::from_slot(c + 1), 0.25));
                }
                if c + 7 < rows && c % 16 == 0 {
                    entries.push((slot::Row::from_slot(c + 7), -0.125));
                }
                entries
            })
            .collect();
        let problem = harness::Problem {
            name: format!("ladder_{rows}"),
            rows,
            structurals: rows,
            matrix: sparse::Lines::from_lines(cols),
            largest: 8.0,
        };
        let mut basic_on: index::Vec<slot::Position, slot::Var> =
            (0..rows).map(|c| problem.var(c)).collect();
        let mut basic_off = basic_on.clone();
        let mut f_on = factor::Factor::new(
            rows,
            rows,
            policy::Hypersparsity::On,
            policy::RefactorTrigger::default(),
            policy::DenseBump::default(),
        );
        let mut f_off = factor::Factor::new(
            rows,
            rows,
            policy::Hypersparsity::Off,
            policy::RefactorTrigger::default(),
            policy::DenseBump::default(),
        );
        assert_eq!(
            f_on.factorise(&mut basic_on, &problem.matrix).unwrap(),
            factor::Factorised::Complete
        );
        assert_eq!(
            f_off.factorise(&mut basic_off, &problem.matrix).unwrap(),
            factor::Factorised::Complete
        );

        // Exercise both sparse unit RHS and denser multi-entry RHS across BTRAN and FTRAN.
        for rhs_count in [1_u32, (rows / 32).max(1), (rows / 5).max(2)] {
            let mut rhs_pos = scattered::Scattered::new(rows);
            let mut rhs_row = scattered::Scattered::new(rows);
            for k in 0..rhs_count {
                let slot = (k.wrapping_mul(17)) % rows;
                rhs_pos
                    .add(
                        slot::Position::from_slot(slot),
                        1.0,
                        scattered::Mode::Sparse,
                    )
                    .unwrap();
                rhs_row
                    .add(slot::Row::from_slot(slot), 1.0, scattered::Mode::Sparse)
                    .unwrap();
            }
            rhs_pos.tidy();
            rhs_row.tidy();

            let mut bout_on = scattered::Scattered::new(rows);
            let mut bout_off = scattered::Scattered::new(rows);
            f_on.btran(&rhs_pos, &mut bout_on, route::Purpose::Unit)
                .unwrap();
            f_off
                .btran(&rhs_pos, &mut bout_off, route::Purpose::Unit)
                .unwrap();
            assert_eq!(
                harness::bits(bout_on.values()),
                harness::bits(bout_off.values())
            );

            let mut fout_on = scattered::Scattered::new(rows);
            let mut fout_off = scattered::Scattered::new(rows);
            f_on.ftran(&rhs_row, &mut fout_on, route::Purpose::Entering)
                .unwrap();
            f_off
                .ftran(&rhs_row, &mut fout_off, route::Purpose::Entering)
                .unwrap();
            assert_eq!(
                harness::bits(fout_on.values()),
                harness::bits(fout_off.values())
            );
        }
    }
}

#[test]
fn upper_btran_dense_drops_subtolerance_and_negative_zero_consistently() {
    let rows = 16_u32;
    let cols: Vec<Vec<(slot::Row, f64)>> = (0..rows)
        .map(|i| {
            // Giant negative diagonal on row 0 drives `value / diag` to tiny negative (< ZERO).
            let coeff = if i == 0 { -(1_i64 << 45) as f64 } else { 1.0 };
            vec![(slot::Row::from_slot(i), coeff)]
        })
        .collect();
    let problem = harness::Problem {
        name: "upper_dense_zero_filter".to_owned(),
        rows,
        structurals: rows,
        matrix: sparse::Lines::from_lines(cols),
        largest: (1_i64 << 45) as f64,
    };

    let make = |hypersparsity: policy::Hypersparsity| {
        let mut f = factor::Factor::new(
            rows,
            rows,
            hypersparsity,
            policy::RefactorTrigger::default(),
            policy::DenseBump::default(),
        );
        let mut basic: index::Vec<slot::Position, slot::Var> =
            (0..rows).map(|c| problem.var(c)).collect();
        assert_eq!(
            f.factorise(&mut basic, &problem.matrix).unwrap(),
            factor::Factorised::Complete
        );
        f
    };

    let mut f_dense = make(policy::Hypersparsity::Off);
    let mut f_sparse = make(policy::Hypersparsity::On);
    let mut rhs = scattered::Scattered::new(rows);
    rhs.add(slot::Position::from_slot(0), 1e-2, scattered::Mode::Sparse)
        .unwrap();
    rhs.add(slot::Position::from_slot(1), 1.0, scattered::Mode::Sparse)
        .unwrap();
    rhs.tidy();

    let mut out_dense = scattered::Scattered::new(rows);
    let mut out_sparse = scattered::Scattered::new(rows);
    f_dense
        .btran(&rhs, &mut out_dense, route::Purpose::Unit)
        .unwrap();
    f_sparse
        .btran(&rhs, &mut out_sparse, route::Purpose::Unit)
        .unwrap();

    assert_eq!(out_dense.keys_slice(), &[slot::Row::from_slot(1)]);
    assert_eq!(out_dense.keys_slice(), out_sparse.keys_slice());
    assert_ne!(out_dense.tracking(), scattered::Index::Lost);
    assert_eq!(
        out_dense.value(slot::Row::from_slot(0)).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn ftran_entering_matches_ftran_bitwise_across_routes_and_column_kinds() {
    let problem = harness::Problem::generated().into_iter().next().unwrap();
    let mut rng = harness::Rng(42);
    let mut basic = problem.walk(&mut rng, problem.rows / 2);

    for density in [0.0, 0.2, 1.0] {
        let mut via_rhs = problem.factor();
        let mut via_direct = problem.factor();
        let mut basic_rhs = basic.clone();
        via_rhs.factorise(&mut basic_rhs, &problem.matrix).unwrap();
        let mut basic_direct = basic.clone();
        via_direct
            .factorise(&mut basic_direct, &problem.matrix)
            .unwrap();

        // Advance both factors with two updates so row etas (FTRAN row updates) are active too.
        for _ in 0..2 {
            let entering = problem.nonbasic(&mut rng, &basic_rhs);
            let rhs_col = problem.column(entering);
            let mut out_a = scattered::Scattered::new(problem.rows);
            let mut out_b = scattered::Scattered::new(problem.rows);
            via_rhs
                .ftran(&rhs_col, &mut out_a, route::Purpose::Entering)
                .unwrap();
            let direct_col = if entering.slot() >= problem.structurals as usize {
                factor::EnteringColumn::Logical(slot::Row::from_slot(
                    u32::try_from(entering.slot()).unwrap() - problem.structurals,
                ))
            } else {
                let (rows, vals) = problem
                    .matrix
                    .line_slices(u32::try_from(entering.slot()).unwrap())
                    .unwrap();
                factor::EnteringColumn::Structural(rows, vals)
            };
            via_direct.ftran_entering(direct_col, &mut out_b).unwrap();
            let entries: Vec<_> = out_a.entries().collect();
            if let Some(leaving) = harness::Problem::leaving(&mut rng, &entries) {
                via_rhs.update(leaving).unwrap();
                via_direct.update(leaving).unwrap();
                *basic_rhs.get_mut(leaving).unwrap() = entering;
                *basic_direct.get_mut(leaving).unwrap() = entering;
            }
        }
        basic = basic_rhs.clone();

        let route = harness::forced_route(density, policy::Hypersparsity::On);

        // Test both structural and logical entering columns.
        let structural_var = (0..problem.structurals)
            .map(|s| problem.var(s))
            .find(|v| !basic_rhs.iter().any(|(_, b)| b == v))
            .unwrap();
        let logical_row = (0..problem.rows)
            .find(|&r| {
                let v = problem.var(problem.structurals + r);
                !basic_rhs.iter().any(|(_, b)| b == &v)
            })
            .map(slot::Row::from_slot)
            .unwrap();

        for (rhs_col, direct_col) in [
            (problem.column(structural_var), {
                let (rows, vals) = problem
                    .matrix
                    .line_slices(u32::try_from(structural_var.slot()).unwrap())
                    .unwrap();
                factor::EnteringColumn::Structural(rows, vals)
            }),
            (
                problem.column(problem.var(problem.structurals + logical_row.slot() as u32)),
                factor::EnteringColumn::Logical(logical_row),
            ),
        ] {
            let mut out_rhs = scattered::Scattered::new(problem.rows);
            let mut out_direct = scattered::Scattered::new(problem.rows);
            via_rhs
                .ftran_with_route(&rhs_col, &mut out_rhs, route::Purpose::Entering, route)
                .unwrap();
            via_direct
                .ftran_entering_with_route(direct_col, &mut out_direct, route)
                .unwrap();

            assert_eq!(out_direct.keys_slice(), out_rhs.keys_slice());
            assert_eq!(
                harness::bits(out_direct.values()),
                harness::bits(out_rhs.values())
            );
            assert_eq!(
                via_direct.workspace.scratch.spike.len(),
                via_rhs.workspace.scratch.spike.len()
            );
            assert_eq!(
                via_direct
                    .workspace
                    .scratch
                    .spike
                    .iter()
                    .map(|&(r, v)| (r, v.to_bits()))
                    .collect::<Vec<_>>(),
                via_rhs
                    .workspace
                    .scratch
                    .spike
                    .iter()
                    .map(|&(r, v)| (r, v.to_bits()))
                    .collect::<Vec<_>>()
            );
            assert_eq!(via_direct.stats, via_rhs.stats);
            assert_eq!(via_direct.schedule, via_rhs.schedule);
        }
    }
}

// A copy owes only what is done on it, and the factor it came from still owes its own work.
#[test]
fn a_fork_drains_only_its_own_work() {
    let problem = harness::Problem::generated().into_iter().last().unwrap();
    let mut rng = harness::Rng(11);
    let mut basic = problem.walk(&mut rng, problem.rows);
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();

    let mut fork = factor.fork();
    assert_eq!(fork.take_delta(), delta::WorkDelta::default());
    let rhs = problem.random_rows(&mut rng);
    let route = harness::forced_route(1.0, policy::Hypersparsity::On);
    problem.solve_with_route(&mut fork, &rhs, route);
    let solved = fork.take_delta();
    assert!(solved.touched.linear.ftran > 0);
    assert_eq!(solved.steps.factor_ops(), 0);

    let owed = factor.take_delta();
    assert!(owed.steps.factor_ops() > 0);
    assert_eq!(owed.touched.linear.ftran, 0);
}
