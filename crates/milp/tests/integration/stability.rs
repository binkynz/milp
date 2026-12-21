//! Multi-seed permutation-invariance, sign-flip invariance, and component ablation-soundness
//! integration tests for [`milp`].
//!
//! Verifies that row permutations, column permutations, variable sign flips, constraint sign
//! flips, and individual presolve/cut/heuristic/symmetry ablations via
//! [`model::BuiltModel::solve_with_ablation`] preserve exact optimal objectives, infeasibility
//! verdicts, and exact feasibility under the original problem formulation.

#[cfg(feature = "vipr")]
use milp::certificate;
use milp::{check, exact, model, options, outcome};
use milp_core::domain;
use milp_core::problem::column as core_column;
use milp_model::ablation;

use crate::support;
use crate::support::oracle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColKind {
    Binary,
    Integer,
    Continuous,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ColSpec {
    lower: i64,
    upper: i64,
    kind: ColKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowSense {
    Le,
    Ge,
    Eq,
}

impl RowSense {
    const fn negate(self) -> Self {
        match self {
            Self::Le => Self::Ge,
            Self::Ge => Self::Le,
            Self::Eq => Self::Eq,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RowSpec {
    terms: Vec<(usize, i64)>,
    sense: RowSense,
    rhs: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct IndicatorSpec {
    trigger: usize,
    active_on: model::ActiveOn,
    mode: model::IndicatorMode,
    terms: Vec<(usize, i64)>,
    sense: RowSense,
    rhs: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CardinalitySpec {
    vars: Vec<usize>,
    sense: model::CardinalitySense,
    rhs: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ObjectiveSpec {
    sense: model::Sense,
    terms: Vec<(usize, i64)>,
    offset: i64,
    hold: oracle::HoldSpec,
}

#[derive(Clone, Debug)]
struct StabilityInstance {
    name: &'static str,
    cols: Vec<ColSpec>,
    rows: Vec<RowSpec>,
    indicators: Vec<IndicatorSpec>,
    cardinalities: Vec<CardinalitySpec>,
    objectives: Vec<ObjectiveSpec>,
    expect_infeasible: bool,
}

struct Transform {
    /// `col_perm[new_idx] = old_idx`.
    col_perm: Vec<usize>,
    /// `col_flipped[old_idx] = true` when `x_old = -x'_new`.
    col_flipped: Vec<bool>,
    /// `row_perm[new_idx] = old_idx`.
    row_perm: Vec<usize>,
    /// `row_flipped[old_idx] = true` when the row is multiplied by `-1`.
    row_flipped: Vec<bool>,
}

fn shuffle_indices(rng: &mut support::SplitMix64, len: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    if len <= 1 {
        return order;
    }
    for i in (1..len).rev() {
        let j = rng.range_usize(0, i);
        order.swap(i, j);
    }
    order
}

fn sample_transform(
    rng: &mut support::SplitMix64,
    inst: &StabilityInstance,
    flip_vars: bool,
    flip_rows: bool,
) -> Transform {
    let ncols = inst.cols.len();
    let nrows = inst.rows.len();
    let col_perm = shuffle_indices(rng, ncols);
    let row_perm = shuffle_indices(rng, nrows);

    // Indicator triggers and cardinality members stay in {0, 1} domain; they still permute.
    let mut keep_binary_domain = vec![false; ncols];
    for ind in &inst.indicators {
        keep_binary_domain[ind.trigger] = true;
    }
    for card in &inst.cardinalities {
        for &v in &card.vars {
            keep_binary_domain[v] = true;
        }
    }

    let col_flipped = (0..ncols)
        .map(|col| flip_vars && !keep_binary_domain[col] && rng.coin(1, 2))
        .collect();
    let row_flipped = (0..nrows).map(|_| flip_rows && rng.coin(1, 2)).collect();
    Transform {
        col_perm,
        col_flipped,
        row_perm,
        row_flipped,
    }
}

fn row_sense_to_constraint(
    expr: model::LinearExpr,
    sense: RowSense,
    rhs: i64,
) -> model::LinearConstraint {
    match sense {
        RowSense::Le => expr.le(rhs),
        RowSense::Ge => expr.ge(rhs),
        RowSense::Eq => expr.eq(rhs),
    }
}

fn row_sense_to_range(sense: RowSense, rhs: i64) -> domain::Range {
    match sense {
        RowSense::Le => domain::Range::AtMost(rhs),
        RowSense::Ge => domain::Range::AtLeast(rhs),
        RowSense::Eq => domain::Range::Equal(rhs),
    }
}

impl StabilityInstance {
    fn single_obj(
        name: &'static str,
        sense: model::Sense,
        cols: Vec<ColSpec>,
        rows: Vec<RowSpec>,
        obj_terms: Vec<(usize, i64)>,
        obj_offset: i64,
        expect_infeasible: bool,
    ) -> Self {
        Self {
            name,
            cols,
            rows,
            indicators: Vec::new(),
            cardinalities: Vec::new(),
            objectives: vec![ObjectiveSpec {
                sense,
                terms: obj_terms,
                offset: obj_offset,
                hold: oracle::HoldSpec::Exact,
            }],
            expect_infeasible,
        }
    }

    fn build(&self) -> model::BuiltModel {
        let mut m = model::Model::new();
        let mut vars = Vec::with_capacity(self.cols.len());
        for (idx, col) in self.cols.iter().enumerate() {
            let name = format!("v{idx}");
            let v = match col.kind {
                ColKind::Binary | ColKind::Integer => {
                    m.int_var_named(name, col.lower..=col.upper).unwrap()
                }
                ColKind::Continuous => m.real_var_named(name, col.lower..=col.upper).unwrap(),
            };
            vars.push(v);
        }

        for row in &self.rows {
            let expr = build_linear_expr(&vars, &row.terms, 0);
            m.constrain(row_sense_to_constraint(expr, row.sense, row.rhs))
                .unwrap();
        }

        for ind in &self.indicators {
            let trigger = model::Trigger::new(vars[ind.trigger], ind.active_on);
            let expr = build_linear_expr(&vars, &ind.terms, 0);
            let payload = row_sense_to_constraint(expr, ind.sense, ind.rhs);
            m.indicator_with_mode(trigger, ind.mode, payload).unwrap();
        }

        for card in &self.cardinalities {
            let members: Vec<model::Var> = card.vars.iter().map(|&idx| vars[idx]).collect();
            m.cardinality(members, card.sense, card.rhs).unwrap();
        }

        for obj_spec in &self.objectives {
            let obj = build_linear_expr(&vars, &obj_spec.terms, obj_spec.offset);
            let hold = match obj_spec.hold {
                oracle::HoldSpec::Exact => model::HoldRule::Exact,
                oracle::HoldSpec::Absolute(tol) => model::HoldRule::Absolute(
                    options::AbsoluteTolerance::new(exact::Rational::from_i64(tol)).unwrap(),
                ),
                oracle::HoldSpec::Relative(num, den) => {
                    model::HoldRule::Relative(options::ToleranceRatio::new(num, den).unwrap())
                }
            };
            m.add_level(obj_spec.sense, obj, hold).unwrap();
        }
        m.build().unwrap()
    }

    fn to_small_milp(&self) -> oracle::SmallMilp {
        oracle::SmallMilp {
            name: String::from(self.name),
            columns: self
                .cols
                .iter()
                .map(|c| oracle::ColumnSpec {
                    lower: c.lower,
                    upper: c.upper,
                    kind: match c.kind {
                        ColKind::Binary | ColKind::Integer => core_column::Integrality::Integer,
                        ColKind::Continuous => core_column::Integrality::Continuous,
                    },
                })
                .collect(),
            rows: self
                .rows
                .iter()
                .map(|r| oracle::RowSpec {
                    terms: r.terms.clone(),
                    range: row_sense_to_range(r.sense, r.rhs),
                })
                .collect(),
            indicators: self
                .indicators
                .iter()
                .map(|ind| oracle::IndicatorSpec {
                    literal: ind.trigger,
                    active_on: ind.active_on,
                    mode: ind.mode,
                    terms: ind.terms.clone(),
                    range: row_sense_to_range(ind.sense, ind.rhs),
                })
                .collect(),
            cardinalities: self
                .cardinalities
                .iter()
                .map(|card| oracle::CardinalitySpec {
                    vars: card.vars.clone(),
                    sense: card.sense,
                    rhs: card.rhs,
                })
                .collect(),
            objectives: self
                .objectives
                .iter()
                .map(|obj| oracle::ObjectiveSpec {
                    sense: obj.sense,
                    terms: obj.terms.clone(),
                    offset: obj.offset,
                    hold: obj.hold.clone(),
                })
                .collect(),
            ties: Vec::new(),
        }
    }

    fn transform(&self, tf: &Transform) -> Self {
        let ncols = self.cols.len();
        let mut inv_col = vec![0_usize; ncols];
        for (new_idx, &old_idx) in tf.col_perm.iter().enumerate() {
            inv_col[old_idx] = new_idx;
        }

        let cols: Vec<ColSpec> = tf
            .col_perm
            .iter()
            .map(|&old_idx| {
                let col = self.cols[old_idx];
                if tf.col_flipped[old_idx] {
                    ColSpec {
                        lower: -col.upper,
                        upper: -col.lower,
                        kind: col.kind,
                    }
                } else {
                    col
                }
            })
            .collect();

        let map_terms = |terms: &[(usize, i64)], r_sign: i64| -> Vec<(usize, i64)> {
            terms
                .iter()
                .map(|&(old_col, coeff)| {
                    let c_sign = if tf.col_flipped[old_col] {
                        -1_i64
                    } else {
                        1_i64
                    };
                    (inv_col[old_col], coeff * c_sign * r_sign)
                })
                .collect()
        };

        let rows: Vec<RowSpec> = tf
            .row_perm
            .iter()
            .map(|&old_row_idx| {
                let row = &self.rows[old_row_idx];
                let r_sign = if tf.row_flipped[old_row_idx] {
                    -1_i64
                } else {
                    1_i64
                };
                let sense = if tf.row_flipped[old_row_idx] {
                    row.sense.negate()
                } else {
                    row.sense
                };
                RowSpec {
                    terms: map_terms(&row.terms, r_sign),
                    sense,
                    rhs: row.rhs * r_sign,
                }
            })
            .collect();

        let indicators: Vec<IndicatorSpec> = self
            .indicators
            .iter()
            .enumerate()
            .map(|(idx, ind)| {
                let flip_payload =
                    !tf.row_flipped.is_empty() && tf.row_flipped[idx % tf.row_flipped.len()];
                let r_sign = if flip_payload { -1_i64 } else { 1_i64 };
                IndicatorSpec {
                    trigger: inv_col[ind.trigger],
                    active_on: ind.active_on,
                    mode: ind.mode,
                    terms: map_terms(&ind.terms, r_sign),
                    sense: if flip_payload {
                        ind.sense.negate()
                    } else {
                        ind.sense
                    },
                    rhs: ind.rhs * r_sign,
                }
            })
            .collect();

        let cardinalities: Vec<CardinalitySpec> = self
            .cardinalities
            .iter()
            .map(|card| CardinalitySpec {
                vars: card.vars.iter().map(|&old_col| inv_col[old_col]).collect(),
                sense: card.sense,
                rhs: card.rhs,
            })
            .collect();

        let objectives: Vec<ObjectiveSpec> = self
            .objectives
            .iter()
            .map(|obj| ObjectiveSpec {
                sense: obj.sense,
                terms: map_terms(&obj.terms, 1),
                offset: obj.offset,
                hold: obj.hold.clone(),
            })
            .collect();

        Self {
            name: self.name,
            cols,
            rows,
            indicators,
            cardinalities,
            objectives,
            expect_infeasible: self.expect_infeasible,
        }
    }
}

fn build_linear_expr(
    vars: &[model::Var],
    terms: &[(usize, i64)],
    offset: i64,
) -> model::LinearExpr {
    let mut expr: model::LinearExpr = terms
        .iter()
        .map(|&(col, coeff)| (vars[col], coeff))
        .collect();
    if offset != 0 {
        expr = expr + exact::Rational::from_i64(offset);
    }
    expr
}

fn unmap_solution(tf: &Transform, sol: &outcome::Solution) -> Vec<exact::Rational> {
    let values = sol.values();
    let mut orig = vec![exact::Rational::ZERO; tf.col_perm.len()];
    for (new_idx, &old_idx) in tf.col_perm.iter().enumerate() {
        let v = values[new_idx].clone();
        orig[old_idx] = if tf.col_flipped[old_idx] { -v } else { v };
    }
    orig
}

fn binary_knapsack_cover() -> StabilityInstance {
    StabilityInstance::single_obj(
        "binary_knapsack_cover",
        model::Sense::Maximize,
        vec![
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            };
            10
        ],
        vec![
            RowSpec {
                terms: vec![(0, 4), (1, 5), (2, 3), (3, 6), (4, 2), (5, 4)],
                sense: RowSense::Le,
                rhs: 13,
            },
            RowSpec {
                terms: vec![(4, 3), (5, 5), (6, 4), (7, 2), (8, 6), (9, 3)],
                sense: RowSense::Le,
                rhs: 14,
            },
            RowSpec {
                terms: vec![(0, 2), (2, 3), (6, 2), (8, 4), (9, 3)],
                sense: RowSense::Le,
                rhs: 8,
            },
            RowSpec {
                terms: vec![(0, 1), (1, 1), (4, 1), (6, 1)],
                sense: RowSense::Ge,
                rhs: 2,
            },
            RowSpec {
                terms: vec![(2, 1), (3, 1), (7, 1), (8, 1), (9, 1)],
                sense: RowSense::Ge,
                rhs: 2,
            },
        ],
        vec![
            (0, 7),
            (1, 9),
            (2, 6),
            (3, 11),
            (4, 4),
            (5, 8),
            (6, 5),
            (7, 3),
            (8, 10),
            (9, 6),
        ],
        3,
        false,
    )
}

fn binary_cover_min() -> StabilityInstance {
    StabilityInstance::single_obj(
        "binary_cover_min",
        model::Sense::Minimize,
        vec![
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            };
            8
        ],
        vec![
            RowSpec {
                terms: vec![(0, 1), (1, 1), (2, 1), (3, 1)],
                sense: RowSense::Ge,
                rhs: 2,
            },
            RowSpec {
                terms: vec![(2, 1), (3, 1), (4, 1), (5, 1)],
                sense: RowSense::Ge,
                rhs: 2,
            },
            RowSpec {
                terms: vec![(4, 1), (5, 1), (6, 1), (7, 1)],
                sense: RowSense::Ge,
                rhs: 2,
            },
            RowSpec {
                terms: vec![(0, 1), (4, 1), (7, 1)],
                sense: RowSense::Le,
                rhs: 2,
            },
        ],
        vec![
            (0, 4),
            (1, 6),
            (2, 5),
            (3, 3),
            (4, 7),
            (5, 2),
            (6, 8),
            (7, 4),
        ],
        2,
        false,
    )
}

fn mixed_integer_general() -> StabilityInstance {
    StabilityInstance::single_obj(
        "mixed_integer_general",
        model::Sense::Minimize,
        vec![
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 4,
                kind: ColKind::Integer,
            },
            ColSpec {
                lower: -2,
                upper: 3,
                kind: ColKind::Integer,
            },
            ColSpec {
                lower: 0,
                upper: 5,
                kind: ColKind::Integer,
            },
            ColSpec {
                lower: 0,
                upper: 4,
                kind: ColKind::Continuous,
            },
            ColSpec {
                lower: -1,
                upper: 3,
                kind: ColKind::Continuous,
            },
        ],
        vec![
            RowSpec {
                terms: vec![(0, 2), (3, 1), (4, -1), (6, 2)],
                sense: RowSense::Ge,
                rhs: 5,
            },
            RowSpec {
                terms: vec![(1, 3), (3, 2), (5, 1), (7, -1)],
                sense: RowSense::Le,
                rhs: 10,
            },
            RowSpec {
                terms: vec![(2, 2), (4, 2), (5, -1), (6, 1), (7, 2)],
                sense: RowSense::Ge,
                rhs: 3,
            },
            RowSpec {
                terms: vec![(0, 1), (1, 1), (2, 1)],
                sense: RowSense::Le,
                rhs: 2,
            },
            RowSpec {
                terms: vec![(3, 1), (4, 1), (5, 1)],
                sense: RowSense::Eq,
                rhs: 5,
            },
            RowSpec {
                terms: vec![(6, 1), (7, 1), (0, -2)],
                sense: RowSense::Le,
                rhs: 4,
            },
        ],
        vec![
            (0, 5),
            (1, -2),
            (2, 4),
            (3, 3),
            (4, -4),
            (5, 2),
            (6, 6),
            (7, -3),
        ],
        -2,
        false,
    )
}

fn equality_implied_bounds() -> StabilityInstance {
    StabilityInstance::single_obj(
        "equality_implied_bounds",
        model::Sense::Minimize,
        vec![
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 6,
                kind: ColKind::Integer,
            },
            ColSpec {
                lower: 0,
                upper: 6,
                kind: ColKind::Integer,
            },
            ColSpec {
                lower: 0,
                upper: 6,
                kind: ColKind::Integer,
            },
            ColSpec {
                lower: 0,
                upper: 6,
                kind: ColKind::Integer,
            },
        ],
        vec![
            RowSpec {
                terms: vec![(4, 1), (5, 1), (6, -1)],
                sense: RowSense::Eq,
                rhs: 2,
            },
            RowSpec {
                terms: vec![(6, 1), (7, 1)],
                sense: RowSense::Eq,
                rhs: 5,
            },
            RowSpec {
                terms: vec![(4, 1), (0, -5)],
                sense: RowSense::Le,
                rhs: 0,
            },
            RowSpec {
                terms: vec![(5, 1), (1, -5)],
                sense: RowSense::Le,
                rhs: 0,
            },
            RowSpec {
                terms: vec![(6, 1), (2, -5)],
                sense: RowSense::Le,
                rhs: 0,
            },
            RowSpec {
                terms: vec![(7, 1), (3, -5)],
                sense: RowSense::Le,
                rhs: 0,
            },
            RowSpec {
                terms: vec![(0, 1), (1, 1), (2, 1), (3, 1)],
                sense: RowSense::Le,
                rhs: 3,
            },
            RowSpec {
                terms: vec![(4, 2), (5, 3), (7, 1)],
                sense: RowSense::Ge,
                rhs: 8,
            },
        ],
        vec![
            (0, 4),
            (1, 3),
            (2, 5),
            (3, 2),
            (4, 2),
            (5, 1),
            (6, -1),
            (7, 3),
        ],
        0,
        false,
    )
}

fn symmetric_packing_cover() -> StabilityInstance {
    StabilityInstance::single_obj(
        "symmetric_packing_cover",
        model::Sense::Minimize,
        vec![
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            };
            8
        ],
        vec![
            RowSpec {
                terms: vec![(0, 1), (1, 1), (2, 1), (3, 1)],
                sense: RowSense::Eq,
                rhs: 2,
            },
            RowSpec {
                terms: vec![(4, 1), (5, 1), (6, 1), (7, 1)],
                sense: RowSense::Eq,
                rhs: 2,
            },
            RowSpec {
                terms: vec![(0, 1), (4, 1)],
                sense: RowSense::Le,
                rhs: 1,
            },
            RowSpec {
                terms: vec![(1, 1), (5, 1)],
                sense: RowSense::Le,
                rhs: 1,
            },
            RowSpec {
                terms: vec![(2, 1), (6, 1)],
                sense: RowSense::Ge,
                rhs: 1,
            },
            RowSpec {
                terms: vec![(3, 1), (7, 1)],
                sense: RowSense::Ge,
                rhs: 1,
            },
        ],
        vec![
            (0, 3),
            (1, 3),
            (2, 5),
            (3, 5),
            (4, 4),
            (5, 4),
            (6, 2),
            (7, 2),
        ],
        1,
        false,
    )
}

fn infeasible_parity_instance() -> StabilityInstance {
    StabilityInstance::single_obj(
        "infeasible_parity",
        model::Sense::Minimize,
        vec![
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            };
            6
        ],
        vec![
            RowSpec {
                terms: vec![(0, 2), (1, 2), (2, 2), (3, 2)],
                sense: RowSense::Eq,
                rhs: 3,
            },
            RowSpec {
                terms: vec![(0, 1), (4, 1)],
                sense: RowSense::Ge,
                rhs: 1,
            },
            RowSpec {
                terms: vec![(1, 1), (5, 1)],
                sense: RowSense::Ge,
                rhs: 1,
            },
            RowSpec {
                terms: vec![(4, 1), (5, 1)],
                sense: RowSense::Le,
                rhs: 1,
            },
            RowSpec {
                terms: vec![(2, 1), (3, 1), (4, -1)],
                sense: RowSense::Ge,
                rhs: 0,
            },
        ],
        vec![(0, 1), (1, 2), (2, 3), (3, 1), (4, 1), (5, 2)],
        0,
        true,
    )
}

fn indicator_activation_and_iff() -> StabilityInstance {
    StabilityInstance {
        name: "indicator_activation_and_iff",
        cols: vec![
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 5,
                kind: ColKind::Integer,
            },
            ColSpec {
                lower: -1,
                upper: 4,
                kind: ColKind::Integer,
            },
            ColSpec {
                lower: 0,
                upper: 5,
                kind: ColKind::Integer,
            },
        ],
        rows: vec![
            RowSpec {
                terms: vec![(3, 1), (4, 1), (5, 1)],
                sense: RowSense::Ge,
                rhs: 5,
            },
            RowSpec {
                terms: vec![(0, 1), (1, 1), (2, 1)],
                sense: RowSense::Ge,
                rhs: 1,
            },
        ],
        indicators: vec![
            // z0 == 1 => x3 >= 3
            IndicatorSpec {
                trigger: 0,
                active_on: model::ActiveOn::One,
                mode: model::IndicatorMode::If,
                terms: vec![(3, 1)],
                sense: RowSense::Ge,
                rhs: 3,
            },
            // z1 == 0 => x4 <= 0
            IndicatorSpec {
                trigger: 1,
                active_on: model::ActiveOn::Zero,
                mode: model::IndicatorMode::If,
                terms: vec![(4, 1)],
                sense: RowSense::Le,
                rhs: 0,
            },
            // z2 == 1 <=> x5 >= 2
            IndicatorSpec {
                trigger: 2,
                active_on: model::ActiveOn::One,
                mode: model::IndicatorMode::Iff,
                terms: vec![(5, 1)],
                sense: RowSense::Ge,
                rhs: 2,
            },
        ],
        cardinalities: Vec::new(),
        objectives: vec![ObjectiveSpec {
            sense: model::Sense::Minimize,
            terms: vec![(0, 4), (1, 3), (2, 5), (3, 2), (4, 1), (5, 3)],
            offset: 1,
            hold: oracle::HoldSpec::Exact,
        }],
        expect_infeasible: false,
    }
}

fn cardinality_knapsack() -> StabilityInstance {
    StabilityInstance {
        name: "cardinality_knapsack",
        cols: vec![
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            };
            8
        ],
        rows: vec![
            RowSpec {
                terms: vec![
                    (0, 3),
                    (1, 5),
                    (2, 2),
                    (3, 4),
                    (4, 6),
                    (5, 1),
                    (6, 3),
                    (7, 4),
                ],
                sense: RowSense::Ge,
                rhs: 10,
            },
            RowSpec {
                terms: vec![(0, 2), (3, 3), (4, 2), (7, 1)],
                sense: RowSense::Le,
                rhs: 5,
            },
        ],
        indicators: Vec::new(),
        cardinalities: vec![
            CardinalitySpec {
                vars: vec![0, 1, 2, 3],
                sense: model::CardinalitySense::AtMost,
                rhs: 2,
            },
            CardinalitySpec {
                vars: vec![4, 5, 6, 7],
                sense: model::CardinalitySense::AtLeast,
                rhs: 2,
            },
            CardinalitySpec {
                vars: vec![1, 2, 5, 6],
                sense: model::CardinalitySense::Equal,
                rhs: 2,
            },
        ],
        objectives: vec![ObjectiveSpec {
            sense: model::Sense::Minimize,
            terms: vec![
                (0, 5),
                (1, 3),
                (2, 4),
                (3, 7),
                (4, 2),
                (5, 6),
                (6, 4),
                (7, 3),
            ],
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        expect_infeasible: false,
    }
}

fn multi_objective_lex() -> StabilityInstance {
    StabilityInstance {
        name: "multi_objective_lex",
        cols: vec![
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            },
            ColSpec {
                lower: 0,
                upper: 3,
                kind: ColKind::Integer,
            },
            ColSpec {
                lower: 0,
                upper: 3,
                kind: ColKind::Integer,
            },
        ],
        rows: vec![
            RowSpec {
                terms: vec![(0, 1), (1, 1), (2, 1), (3, 1)],
                sense: RowSense::Ge,
                rhs: 2,
            },
            RowSpec {
                terms: vec![(4, 1), (5, 1), (0, -1), (1, -1)],
                sense: RowSense::Ge,
                rhs: 1,
            },
            RowSpec {
                terms: vec![(2, 2), (3, 1), (4, 1), (5, -1)],
                sense: RowSense::Le,
                rhs: 4,
            },
        ],
        indicators: Vec::new(),
        cardinalities: Vec::new(),
        objectives: vec![
            ObjectiveSpec {
                sense: model::Sense::Minimize,
                terms: vec![(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1)],
                offset: 0,
                hold: oracle::HoldSpec::Exact,
            },
            ObjectiveSpec {
                sense: model::Sense::Maximize,
                terms: vec![(0, 3), (1, 1), (2, 4), (3, 2), (4, 2), (5, -1)],
                offset: 2,
                hold: oracle::HoldSpec::Exact,
            },
        ],
        expect_infeasible: false,
    }
}

fn suite() -> Vec<StabilityInstance> {
    vec![
        binary_knapsack_cover(),
        mixed_integer_general(),
        equality_implied_bounds(),
        symmetric_packing_cover(),
        infeasible_parity_instance(),
        indicator_activation_and_iff(),
        cardinality_knapsack(),
        multi_objective_lex(),
    ]
}

fn solve_and_verify_baseline(inst: &StabilityInstance) -> (model::BuiltModel, outcome::Outcome) {
    let built = inst.build();
    let opts = options::Options::new().with_emphasis(options::Emphasis::Thorough);
    let out = built
        .solve(&opts)
        .unwrap_or_else(|e| panic!("{}: baseline solve failed: {e}", inst.name));
    support::assert_outcome_valid(inst.name, &built, &out);

    if inst.expect_infeasible {
        assert!(
            matches!(out, outcome::Outcome::Infeasible(_)),
            "{}: expected Infeasible, got {out:?}",
            inst.name
        );
    } else {
        assert!(
            out.is_optimal(),
            "{}: expected Optimal, got {out:?}",
            inst.name
        );
    }

    // Cross-check pure-integer instances against the independent brute-force oracle once.
    if inst
        .cols
        .iter()
        .all(|c| !matches!(c.kind, ColKind::Continuous))
    {
        let oracle_out = oracle::BruteForce::with_limit(20_000).solve(&inst.to_small_milp());
        match (&oracle_out, &out) {
            (oracle::OracleOutcome::Optimal { objectives, .. }, outcome::Outcome::Optimal(opt)) => {
                let expected: Vec<exact::Rational> =
                    objectives.iter().map(support::to_facade_rational).collect();
                assert_eq!(
                    opt.objectives(),
                    expected.as_slice(),
                    "{}: baseline objectives differ from brute-force oracle",
                    inst.name
                );
            }
            (oracle::OracleOutcome::Infeasible, outcome::Outcome::Infeasible(_)) => {}
            (oracle::OracleOutcome::Incomplete, _) => {}
            other => panic!("{}: oracle/solver mismatch: {other:?}", inst.name),
        }
    }

    (built, out)
}

fn assert_matches_baseline(
    label: &str,
    orig_built: &model::BuiltModel,
    baseline: &outcome::Outcome,
    target_built: &model::BuiltModel,
    out: &outcome::Outcome,
    tf: Option<&Transform>,
) {
    support::assert_outcome_valid(label, target_built, out);
    match (baseline, out) {
        (outcome::Outcome::Infeasible(_), outcome::Outcome::Infeasible(_)) => {}
        (outcome::Outcome::Optimal(base_opt), outcome::Outcome::Optimal(got_opt)) => {
            assert_eq!(
                got_opt.objectives(),
                base_opt.objectives(),
                "{label}: exact objective vector mismatch"
            );
            let mapped = match tf {
                Some(t) => unmap_solution(t, out.solution().unwrap()),
                None => got_opt.values().to_vec(),
            };
            let report = check::check_point(orig_built, &mapped, check::CheckMode::Integral)
                .unwrap_or_else(|err| {
                    panic!("{label}: solution rejected against original model: {err}")
                });
            assert_eq!(
                report.objectives.as_slice(),
                base_opt.objectives(),
                "{label}: original-model evaluated objective vector mismatch"
            );
        }
        other => panic!("{label}: outcome status mismatch: {other:?}"),
    }
}

#[test]
fn permutation_and_sign_invariance_across_seeds() {
    let instances = suite();
    let mut rng = support::SplitMix64::new(0x57AB_1117_0000_0001);

    for inst in &instances {
        let (orig_built, baseline) = solve_and_verify_baseline(inst);

        for seed_idx in 0..6_u64 {
            let flip_vars = seed_idx % 2 == 1;
            let flip_rows = seed_idx >= 2;
            let tf = sample_transform(&mut rng, inst, flip_vars, flip_rows);
            let permuted = inst.transform(&tf);
            let perm_built = permuted.build();
            let opts = options::Options::new()
                .with_emphasis(options::Emphasis::Thorough)
                .with_seed(rng.next_u64());
            let out = perm_built
                .solve(&opts)
                .unwrap_or_else(|e| panic!("{}_seed{seed_idx}: solve failed: {e}", inst.name));
            let label = format!("{}_perm_seed{seed_idx}", inst.name);
            assert_matches_baseline(&label, &orig_built, &baseline, &perm_built, &out, Some(&tf));
        }
    }
}

#[test]
fn permutation_invariance_property_sweep() {
    let instances = suite();
    let baselines: Vec<(model::BuiltModel, outcome::Outcome)> =
        instances.iter().map(solve_and_verify_baseline).collect();

    // Honors PROPTEST_CASES automatically (fast locally, deep nightly stress sweep).
    let cases = milp_testkit::proptest_config(24).cases;
    let mut rng = support::SplitMix64::new(0x57AB_1117_5EED_C0DE);

    for case_idx in 0..cases {
        let idx = rng.range_usize(0, instances.len() - 1);
        let inst = &instances[idx];
        let (orig_built, baseline) = &baselines[idx];

        let tf = sample_transform(&mut rng, inst, true, true);
        let permuted = inst.transform(&tf);
        let perm_built = permuted.build();
        let emphasis = match case_idx % 3 {
            0 => options::Emphasis::Minimal,
            1 => options::Emphasis::Balanced,
            _ => options::Emphasis::Thorough,
        };
        let opts = options::Options::new()
            .with_emphasis(emphasis)
            .with_seed(rng.next_u64());
        let out = perm_built
            .solve(&opts)
            .unwrap_or_else(|e| panic!("case {case_idx} ({}): solve failed: {e}", inst.name));
        let label = format!("{}_sweep_case{case_idx}_{emphasis:?}", inst.name);
        assert_matches_baseline(&label, orig_built, baseline, &perm_built, &out, Some(&tf));
    }
}

fn check_ablation_case(
    label: &str,
    built: &model::BuiltModel,
    baseline: &outcome::Outcome,
    ablation: &ablation::AblationOverrides,
) {
    let opts = options::Options::new().with_emphasis(options::Emphasis::Thorough);
    let out = built
        .solve_with_ablation(&opts, ablation, None, None)
        .unwrap_or_else(|e| panic!("{label}: solve_with_ablation failed: {e}"));
    assert_matches_baseline(label, built, baseline, built, &out, None);
}

#[test]
fn ablation_disabling_presolve_rules_preserves_optimum() {
    let selected = [
        binary_knapsack_cover(),
        mixed_integer_general(),
        equality_implied_bounds(),
        infeasible_parity_instance(),
        indicator_activation_and_iff(),
        cardinality_knapsack(),
        multi_objective_lex(),
    ];

    for inst in &selected {
        let (built, baseline) = solve_and_verify_baseline(inst);

        for rule in ablation::PresolveRuleId::ALL {
            let mut ablation = ablation::AblationOverrides::new();
            ablation.disable(ablation::ComponentId::Presolve(rule));
            let label = format!("{}_disable_presolve_{rule}", inst.name);
            check_ablation_case(&label, &built, &baseline, &ablation);
        }

        let mut all_off = ablation::AblationOverrides::new();
        for rule in ablation::PresolveRuleId::ALL {
            all_off.disable(ablation::ComponentId::Presolve(rule));
        }
        check_ablation_case(
            &format!("{}_disable_all_presolve", inst.name),
            &built,
            &baseline,
            &all_off,
        );
    }
}

#[test]
fn ablation_disabling_cut_families_preserves_optimum() {
    let selected = [
        binary_knapsack_cover(),
        mixed_integer_general(),
        equality_implied_bounds(),
        infeasible_parity_instance(),
        indicator_activation_and_iff(),
        cardinality_knapsack(),
        multi_objective_lex(),
    ];

    for inst in &selected {
        let (built, baseline) = solve_and_verify_baseline(inst);

        for family in ablation::CutFamily::ALL {
            let mut ablation = ablation::AblationOverrides::new();
            ablation.disable(ablation::ComponentId::Cut(family));
            let label = format!("{}_disable_cut_{family}", inst.name);
            check_ablation_case(&label, &built, &baseline, &ablation);
        }

        let mut all_off = ablation::AblationOverrides::new();
        for family in ablation::CutFamily::ALL {
            all_off.disable(ablation::ComponentId::Cut(family));
        }
        check_ablation_case(
            &format!("{}_disable_all_cuts", inst.name),
            &built,
            &baseline,
            &all_off,
        );
    }
}

#[test]
fn ablation_disabling_heuristics_preserves_optimum() {
    let selected = [
        binary_knapsack_cover(),
        mixed_integer_general(),
        equality_implied_bounds(),
        indicator_activation_and_iff(),
        cardinality_knapsack(),
        multi_objective_lex(),
    ];

    for inst in &selected {
        let (built, baseline) = solve_and_verify_baseline(inst);

        for heur in ablation::HeurRuleId::ALL {
            let mut ablation = ablation::AblationOverrides::new();
            ablation.disable(ablation::ComponentId::Heur(heur));
            let label = format!("{}_disable_heur_{heur}", inst.name);
            check_ablation_case(&label, &built, &baseline, &ablation);
        }

        let mut all_off = ablation::AblationOverrides::new();
        for heur in ablation::HeurRuleId::ALL {
            all_off.disable(ablation::ComponentId::Heur(heur));
        }
        check_ablation_case(
            &format!("{}_disable_all_heuristics", inst.name),
            &built,
            &baseline,
            &all_off,
        );
    }
}

#[test]
fn ablation_symmetry_effort_scaling_and_determinism() {
    let inst = symmetric_packing_cover();
    let (built, baseline) = solve_and_verify_baseline(&inst);

    for sym in ablation::SymmetryKind::ALL {
        let mut ablation = ablation::AblationOverrides::new();
        ablation.disable(ablation::ComponentId::Symmetry(sym));
        check_ablation_case(
            &format!("{}_disable_sym_{sym}", inst.name),
            &built,
            &baseline,
            &ablation,
        );
    }

    let mut scaled = ablation::AblationOverrides::new();
    for rule in ablation::PresolveRuleId::ALL {
        scaled.set_scale(ablation::ComponentId::Presolve(rule), 250);
    }
    for family in ablation::CutFamily::ALL {
        scaled.set_scale(ablation::ComponentId::Cut(family), 250);
    }
    for heur in ablation::HeurRuleId::ALL {
        scaled.set_scale(ablation::ComponentId::Heur(heur), 250);
    }
    for sym in ablation::SymmetryKind::ALL {
        scaled.set_scale(ablation::ComponentId::Symmetry(sym), 0);
    }

    let opts = options::Options::new().with_emphasis(options::Emphasis::Thorough);
    let out_a = built
        .solve_with_ablation(&opts, &scaled, None, None)
        .unwrap();
    let out_b = built
        .solve_with_ablation(&opts, &scaled, None, None)
        .unwrap();
    assert_matches_baseline("scaled_ablation_a", &built, &baseline, &built, &out_a, None);
    assert_eq!(out_a.solution(), out_b.solution());
    assert_eq!(out_a.stats(), out_b.stats());
}

#[cfg(feature = "vipr")]
#[test]
fn certified_vipr_on_permuted_small_instances() {
    let certified_suite = [
        binary_cover_min(),
        mixed_integer_general(),
        equality_implied_bounds(),
        infeasible_parity_instance(),
    ];
    let mut rng = support::SplitMix64::new(0xCE47_1F1E_0000_2026);

    for inst in &certified_suite {
        let (orig_built, baseline) = solve_and_verify_baseline(inst);

        for seed_idx in 0..3_u64 {
            let flip_rows = seed_idx >= 1;
            let tf = sample_transform(&mut rng, inst, true, flip_rows);
            let permuted = inst.transform(&tf);
            let perm_built = permuted.build();
            let opts = options::Options::new()
                .with_certification(options::Certification::new())
                .with_seed(rng.next_u64());
            let out = perm_built
                .solve_certified(&opts)
                .unwrap_or_else(|e| panic!("{}_vipr_seed{seed_idx}: solve failed: {e}", inst.name));
            let label = format!("{}_vipr_perm_seed{seed_idx}", inst.name);
            assert_matches_baseline(&label, &orig_built, &baseline, &perm_built, &out, Some(&tf));

            let cert = out
                .certificate()
                .unwrap_or_else(|| panic!("{label}: missing certificate"));
            assert!(
                cert.is_certified(),
                "{label}: expected Certified, got reason {:?}",
                cert.uncertified_reason()
            );
            cert.verify()
                .unwrap_or_else(|e| panic!("{label}: certificate verify failed: {e}"));
            let bytes = cert
                .vipr_bytes()
                .unwrap_or_else(|e| panic!("{label}: vipr_bytes failed: {e}"));
            let text = std::str::from_utf8(bytes).expect("valid utf-8 vipr");
            certificate::verify_vipr_str(text)
                .unwrap_or_else(|e| panic!("{label}: verify_vipr_str failed: {e}"));
        }
    }
}
