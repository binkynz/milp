//! Curated deterministic corpus seed fixtures for all `milp` fuzz targets.

use milp_core::domain;
use milp_core::model::column as core_column;

use crate::fuzz;

/// Curated deterministic seed cases for `lp_exact` covering optimal, infeasible, unbounded,
/// degenerate, near-`Bounds::MIN`, fixed-column, and ranged-row LPs.
pub(super) fn curated_lp_seeds() -> Vec<(&'static str, fuzz::FuzzLp)> {
    vec![
        (
            "01_bounded_optimal.bin",
            fuzz::FuzzLp {
                sense: fuzz::FuzzSense::Minimize,
                bounds: vec![
                    fuzz::FuzzLpBound::Bounded {
                        lower: 0,
                        upper: 10,
                    },
                    fuzz::FuzzLpBound::Bounded {
                        lower: 0,
                        upper: 10,
                    },
                    fuzz::FuzzLpBound::Bounded {
                        lower: -4,
                        upper: 8,
                    },
                ],
                rows: vec![
                    fuzz::canonical_row([(0, 2), (1, 1)], domain::Range::AtLeast(5)),
                    fuzz::canonical_row([(0, 1), (1, 3), (2, -1)], domain::Range::AtLeast(6)),
                    fuzz::canonical_row(
                        [(0, 1), (1, 1), (2, 1)],
                        domain::Range::between(2, 12).unwrap_or(domain::Range::Equal(2)),
                    ),
                ],
                costs: vec![3, 2, 1],
            },
        ),
        (
            "02_infeasible_farkas.bin",
            fuzz::FuzzLp {
                sense: fuzz::FuzzSense::Minimize,
                bounds: vec![
                    fuzz::FuzzLpBound::Bounded {
                        lower: 0,
                        upper: 10,
                    },
                    fuzz::FuzzLpBound::Bounded {
                        lower: 0,
                        upper: 10,
                    },
                ],
                rows: vec![
                    fuzz::canonical_row([(0, 1), (1, 1)], domain::Range::AtLeast(9)),
                    fuzz::canonical_row([(0, 1), (1, 1)], domain::Range::AtMost(5)),
                ],
                costs: vec![1, 1],
            },
        ),
        (
            "03_unbounded_ray.bin",
            fuzz::FuzzLp {
                sense: fuzz::FuzzSense::Maximize,
                bounds: vec![fuzz::FuzzLpBound::AtLeast(0), fuzz::FuzzLpBound::Free],
                rows: vec![fuzz::canonical_row(
                    [(0, 1), (1, -1)],
                    domain::Range::AtMost(2),
                )],
                costs: vec![1, 1],
            },
        ),
        (
            "04_degenerate_vertex.bin",
            fuzz::FuzzLp {
                sense: fuzz::FuzzSense::Minimize,
                bounds: vec![
                    fuzz::FuzzLpBound::Bounded {
                        lower: 0,
                        upper: 10,
                    },
                    fuzz::FuzzLpBound::Bounded {
                        lower: 0,
                        upper: 10,
                    },
                    fuzz::FuzzLpBound::Bounded {
                        lower: 0,
                        upper: 10,
                    },
                ],
                rows: vec![
                    fuzz::canonical_row([(0, 1), (1, 1)], domain::Range::AtLeast(4)),
                    fuzz::canonical_row([(0, 2), (1, 1)], domain::Range::AtLeast(6)),
                    fuzz::canonical_row([(0, 1), (1, 2)], domain::Range::AtLeast(6)),
                    fuzz::canonical_row([(0, 1), (1, 1), (2, 1)], domain::Range::AtLeast(4)),
                ],
                costs: vec![1, 1, 0],
            },
        ),
        (
            "05_near_min_bounds.bin",
            fuzz::FuzzLp {
                sense: fuzz::FuzzSense::Minimize,
                bounds: vec![
                    fuzz::FuzzLpBound::Bounded {
                        lower: fuzz::NEAR_MIN_BASE,
                        upper: fuzz::NEAR_MIN_BASE + 10,
                    },
                    fuzz::FuzzLpBound::Bounded {
                        lower: fuzz::NEAR_MIN_BASE,
                        upper: fuzz::NEAR_MIN_BASE + 10,
                    },
                ],
                rows: vec![fuzz::canonical_row(
                    [(0, 1), (1, 1)],
                    domain::Range::AtLeast(fuzz::NEAR_MIN_BASE.saturating_mul(2) + 5),
                )],
                costs: vec![3, 2],
            },
        ),
        (
            "06_fixed_and_maximize.bin",
            fuzz::FuzzLp {
                sense: fuzz::FuzzSense::Maximize,
                bounds: vec![
                    fuzz::FuzzLpBound::Bounded { lower: 3, upper: 3 },
                    fuzz::FuzzLpBound::Bounded {
                        lower: -5,
                        upper: 7,
                    },
                    fuzz::FuzzLpBound::AtMost(4),
                ],
                rows: vec![
                    fuzz::canonical_row(
                        [(0, 1), (1, 2), (2, 1)],
                        domain::Range::between(1, 11).unwrap_or(domain::Range::Equal(1)),
                    ),
                    fuzz::canonical_row([(1, -1), (2, 1)], domain::Range::AtLeast(-2)),
                ],
                costs: vec![4, 3, 2],
            },
        ),
    ]
}

/// Curated deterministic seed cases for `milp_exact`.
pub(super) fn curated_milp_seeds() -> Vec<(&'static str, fuzz::FuzzMilp)> {
    vec![
        (
            "01_pure_binary_knapsack.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Maximize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    5
                ],
                rows: vec![
                    fuzz::canonical_row(
                        [(0, 4), (1, 5), (2, 6), (3, 7), (4, 3)],
                        domain::Range::AtMost(13),
                    ),
                    fuzz::canonical_row([(0, 1), (1, 1), (2, 1)], domain::Range::AtMost(2)),
                ],
                objectives: vec![vec![9, 11, 13, 15, 7]],
            },
        ),
        (
            "02_mixed_cont_binary.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    },
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    },
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 6,
                        kind: core_column::Integrality::Continuous,
                    },
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 6,
                        kind: core_column::Integrality::Continuous,
                    },
                ],
                rows: vec![
                    fuzz::canonical_row([(0, -3), (2, 1)], domain::Range::AtMost(0)),
                    fuzz::canonical_row([(1, -4), (3, 1)], domain::Range::AtMost(0)),
                    fuzz::canonical_row([(2, 2), (3, 3)], domain::Range::AtLeast(7)),
                ],
                objectives: vec![vec![4, 5, 2, 1]],
            },
        ),
        (
            "03_infeasible_ip_gap.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    3
                ],
                rows: vec![fuzz::canonical_row(
                    [(0, 2), (1, 2), (2, 2)],
                    domain::Range::Equal(3),
                )],
                objectives: vec![vec![1, 2, 3]],
            },
        ),
        (
            "04_degenerate_tied.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    4
                ],
                rows: vec![
                    fuzz::canonical_row([(0, 1), (1, 1), (2, 1), (3, 1)], domain::Range::Equal(2)),
                    fuzz::canonical_row([(0, 1), (1, 1)], domain::Range::AtLeast(1)),
                    fuzz::canonical_row([(2, 1), (3, 1)], domain::Range::AtMost(1)),
                ],
                objectives: vec![vec![3, 3, 3, 3]],
            },
        ),
        (
            "05_lexicographic_two_level.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    4
                ],
                rows: vec![
                    fuzz::canonical_row(
                        [(0, 1), (1, 1), (2, 1), (3, 1)],
                        domain::Range::AtLeast(2),
                    ),
                    fuzz::canonical_row([(0, 2), (1, 2), (2, 3), (3, 3)], domain::Range::AtMost(5)),
                ],
                objectives: vec![vec![2, 2, 3, 3], vec![5, 1, 4, 2]],
            },
        ),
        (
            "06_near_min_integer.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: fuzz::NEAR_MIN_BASE,
                        upper: fuzz::NEAR_MIN_BASE + 3,
                        kind: core_column::Integrality::Integer,
                    },
                    fuzz::FuzzMilpCol {
                        lower: fuzz::NEAR_MIN_BASE,
                        upper: fuzz::NEAR_MIN_BASE + 3,
                        kind: core_column::Integrality::Integer,
                    },
                ],
                rows: vec![fuzz::canonical_row(
                    [(0, 1), (1, 1)],
                    domain::Range::AtLeast(fuzz::NEAR_MIN_BASE.saturating_mul(2) + 3),
                )],
                objectives: vec![vec![2, 3]],
            },
        ),
    ]
}

/// Curated deterministic seed cases for `cut_validity`.
pub(super) fn curated_cut_seeds() -> Vec<(&'static str, fuzz::FuzzMilp)> {
    vec![
        (
            "01_knapsack_cover.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    5
                ],
                rows: vec![fuzz::canonical_row(
                    [(0, 4), (1, 4), (2, 4), (3, 3), (4, 3)],
                    domain::Range::AtMost(9),
                )],
                objectives: vec![vec![-5, -5, -5, -4, -4]],
            },
        ),
        (
            "02_gomory_fractional.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 5,
                        kind: core_column::Integrality::Integer,
                    };
                    3
                ],
                rows: vec![
                    fuzz::canonical_row([(0, 2), (1, 3), (2, 2)], domain::Range::AtLeast(5)),
                    fuzz::canonical_row([(0, 3), (1, 2), (2, 2)], domain::Range::AtLeast(5)),
                ],
                objectives: vec![vec![1, 1, 1]],
            },
        ),
        (
            "03_clique_conflict.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    4
                ],
                rows: vec![
                    fuzz::canonical_row([(0, 1), (1, 1)], domain::Range::AtMost(1)),
                    fuzz::canonical_row([(0, 1), (2, 1)], domain::Range::AtMost(1)),
                    fuzz::canonical_row([(0, 1), (3, 1)], domain::Range::AtMost(1)),
                    fuzz::canonical_row([(1, 1), (2, 1)], domain::Range::AtMost(1)),
                    fuzz::canonical_row([(1, 1), (3, 1)], domain::Range::AtMost(1)),
                    fuzz::canonical_row([(2, 1), (3, 1)], domain::Range::AtMost(1)),
                ],
                objectives: vec![vec![-1, -1, -1, -1]],
            },
        ),
        (
            "04_zerohalf_parity.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    4
                ],
                rows: vec![
                    fuzz::canonical_row([(0, 1), (1, 1)], domain::Range::AtMost(1)),
                    fuzz::canonical_row([(1, 1), (2, 1)], domain::Range::AtMost(1)),
                    fuzz::canonical_row([(0, 1), (2, 1)], domain::Range::AtMost(1)),
                    fuzz::canonical_row([(2, 1), (3, 1)], domain::Range::AtMost(1)),
                ],
                objectives: vec![vec![-3, -3, -3, -2]],
            },
        ),
        (
            "05_mixed_flow_implied.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    },
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    },
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 6,
                        kind: core_column::Integrality::Continuous,
                    },
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 6,
                        kind: core_column::Integrality::Continuous,
                    },
                ],
                rows: vec![
                    fuzz::canonical_row([(0, -4), (2, 1)], domain::Range::AtMost(0)),
                    fuzz::canonical_row([(1, -4), (3, 1)], domain::Range::AtMost(0)),
                    fuzz::canonical_row([(2, 1), (3, 1)], domain::Range::AtLeast(5)),
                ],
                objectives: vec![vec![3, 4, 1, 1]],
            },
        ),
        (
            "06_infeasible_ip_cuts.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    3
                ],
                rows: vec![fuzz::canonical_row(
                    [(0, 2), (1, 2), (2, 2)],
                    domain::Range::Equal(3),
                )],
                objectives: vec![vec![1, 1, 1]],
            },
        ),
    ]
}

/// Curated deterministic seed cases for `vipr_verify`.
pub(super) fn curated_vipr_seeds() -> Vec<(&'static str, fuzz::FuzzMilp)> {
    vec![
        (
            "01_branching_maximize.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Maximize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    5
                ],
                rows: vec![
                    fuzz::canonical_row(
                        [(0, 5), (1, 7), (2, 9), (3, 11), (4, 13)],
                        domain::Range::AtMost(20),
                    ),
                    fuzz::canonical_row([(0, 2), (1, 2), (2, 2)], domain::Range::AtMost(3)),
                    fuzz::canonical_row([(2, 2), (3, 2), (4, 2)], domain::Range::AtMost(3)),
                ],
                objectives: vec![vec![10, 15, 19, 23, 27]],
            },
        ),
        (
            "02_infeasible_proof.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    3
                ],
                rows: vec![fuzz::canonical_row(
                    [(0, 2), (1, 2), (2, 2)],
                    domain::Range::Equal(3),
                )],
                objectives: vec![vec![1, 2, 3]],
            },
        ),
        (
            "03_mixed_fractional_opt.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    },
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    },
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 5,
                        kind: core_column::Integrality::Continuous,
                    },
                ],
                rows: vec![fuzz::canonical_row(
                    [(0, 1), (1, 1), (2, 2)],
                    domain::Range::AtLeast(3),
                )],
                objectives: vec![vec![4, 5, 3]],
            },
        ),
        (
            "04_offset_nongcd.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 7,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    3
                ],
                rows: vec![fuzz::canonical_row(
                    [(0, 2), (1, 2), (2, 2)],
                    domain::Range::AtLeast(3),
                )],
                objectives: vec![vec![2, 4, 6]],
            },
        ),
        (
            "05_degenerate_fixed.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: 2,
                        upper: 2,
                        kind: core_column::Integrality::Integer,
                    },
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 3,
                        kind: core_column::Integrality::Integer,
                    },
                    fuzz::FuzzMilpCol {
                        lower: 0,
                        upper: 3,
                        kind: core_column::Integrality::Integer,
                    },
                ],
                rows: vec![
                    fuzz::canonical_row([(0, 1), (1, 1), (2, 1)], domain::Range::Equal(5)),
                    fuzz::canonical_row([(1, 1), (2, 1)], domain::Range::AtLeast(3)),
                ],
                objectives: vec![vec![1, 2, 2]],
            },
        ),
        (
            "06_near_min_bounds.bin",
            fuzz::FuzzMilp {
                sense: fuzz::FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    fuzz::FuzzMilpCol {
                        lower: fuzz::NEAR_MIN_BASE,
                        upper: fuzz::NEAR_MIN_BASE + 3,
                        kind: core_column::Integrality::Integer,
                    },
                    fuzz::FuzzMilpCol {
                        lower: fuzz::NEAR_MIN_BASE,
                        upper: fuzz::NEAR_MIN_BASE + 3,
                        kind: core_column::Integrality::Integer,
                    },
                ],
                rows: vec![fuzz::canonical_row(
                    [(0, 1), (1, 1)],
                    domain::Range::AtLeast(fuzz::NEAR_MIN_BASE.saturating_mul(2) + 3),
                )],
                objectives: vec![vec![2, 3]],
            },
        ),
    ]
}
