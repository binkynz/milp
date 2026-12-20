//! Multi-seed permutation-invariance, sign-flip invariance, and component ablation-soundness
//! integration tests for [`milp`].
//!
//! Verifies that row permutations, column permutations, variable sign flips, constraint sign
//! flips, and individual presolve/cut/heuristic/symmetry ablations via
//! [`model::BuiltModel::solve_with_ablation`] preserve exact optimal objectives, infeasibility
//! verdicts, and exact feasibility under the original problem formulation.

use milp::{check, exact, model, options, outcome};
use milp_core::domain;
use milp_core::problem::column as core_column;
use milp_model::ablation::{
    AblationOverrides, ComponentId, CutFamily, HeurRuleId, PresolveRuleId, SymmetryKind,
};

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

#[derive(Clone, Debug)]
struct StabilityInstance {
    name: &'static str,
    sense: model::Sense,
    cols: Vec<ColSpec>,
    rows: Vec<RowSpec>,
    obj_terms: Vec<(usize, i64)>,
    obj_offset: i64,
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
    let col_flipped = (0..ncols).map(|_| flip_vars && rng.coin(1, 2)).collect();
    let row_flipped = (0..nrows).map(|_| flip_rows && rng.coin(1, 2)).collect();
    Transform {
        col_perm,
        col_flipped,
        row_perm,
        row_flipped,
    }
}

impl StabilityInstance {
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
            let c = match row.sense {
                RowSense::Le => expr.le(row.rhs),
                RowSense::Ge => expr.ge(row.rhs),
                RowSense::Eq => expr.eq(row.rhs),
            };
            m.constrain(c).unwrap();
        }

        let obj = build_linear_expr(&vars, &self.obj_terms, self.obj_offset);
        m.add_level(self.sense, obj, model::HoldRule::Exact)
            .unwrap();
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
                    range: match r.sense {
                        RowSense::Le => domain::Range::AtMost(r.rhs),
                        RowSense::Ge => domain::Range::AtLeast(r.rhs),
                        RowSense::Eq => domain::Range::Equal(r.rhs),
                    },
                })
                .collect(),
            indicators: Vec::new(),
            cardinalities: Vec::new(),
            objectives: vec![oracle::ObjectiveSpec {
                sense: self.sense,
                terms: self.obj_terms.clone(),
                offset: self.obj_offset,
                hold: oracle::HoldSpec::Exact,
            }],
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
                let terms = row
                    .terms
                    .iter()
                    .map(|&(old_col, coeff)| {
                        let c_sign = if tf.col_flipped[old_col] {
                            -1_i64
                        } else {
                            1_i64
                        };
                        (inv_col[old_col], coeff * c_sign * r_sign)
                    })
                    .collect();
                let sense = if tf.row_flipped[old_row_idx] {
                    row.sense.negate()
                } else {
                    row.sense
                };
                RowSpec {
                    terms,
                    sense,
                    rhs: row.rhs * r_sign,
                }
            })
            .collect();

        let obj_terms = self
            .obj_terms
            .iter()
            .map(|&(old_col, coeff)| {
                let c_sign = if tf.col_flipped[old_col] {
                    -1_i64
                } else {
                    1_i64
                };
                (inv_col[old_col], coeff * c_sign)
            })
            .collect();

        Self {
            name: self.name,
            sense: self.sense,
            cols,
            rows,
            obj_terms,
            obj_offset: self.obj_offset,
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
    StabilityInstance {
        name: "binary_knapsack_cover",
        sense: model::Sense::Maximize,
        cols: vec![
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            };
            10
        ],
        rows: vec![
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
        obj_terms: vec![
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
        obj_offset: 3,
        expect_infeasible: false,
    }
}

fn mixed_integer_general() -> StabilityInstance {
    StabilityInstance {
        name: "mixed_integer_general",
        sense: model::Sense::Minimize,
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
        rows: vec![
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
        obj_terms: vec![
            (0, 5),
            (1, -2),
            (2, 4),
            (3, 3),
            (4, -4),
            (5, 2),
            (6, 6),
            (7, -3),
        ],
        obj_offset: -2,
        expect_infeasible: false,
    }
}

fn equality_implied_bounds() -> StabilityInstance {
    StabilityInstance {
        name: "equality_implied_bounds",
        sense: model::Sense::Minimize,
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
        rows: vec![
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
        obj_terms: vec![
            (0, 4),
            (1, 3),
            (2, 5),
            (3, 2),
            (4, 2),
            (5, 1),
            (6, -1),
            (7, 3),
        ],
        obj_offset: 0,
        expect_infeasible: false,
    }
}

fn symmetric_packing_cover() -> StabilityInstance {
    StabilityInstance {
        name: "symmetric_packing_cover",
        sense: model::Sense::Minimize,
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
        obj_terms: vec![
            (0, 3),
            (1, 3),
            (2, 5),
            (3, 5),
            (4, 4),
            (5, 4),
            (6, 2),
            (7, 2),
        ],
        obj_offset: 1,
        expect_infeasible: false,
    }
}

fn infeasible_parity_instance() -> StabilityInstance {
    StabilityInstance {
        name: "infeasible_parity",
        sense: model::Sense::Minimize,
        cols: vec![
            ColSpec {
                lower: 0,
                upper: 1,
                kind: ColKind::Binary,
            };
            6
        ],
        rows: vec![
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
        obj_terms: vec![(0, 1), (1, 2), (2, 3), (3, 1), (4, 1), (5, 2)],
        obj_offset: 0,
        expect_infeasible: true,
    }
}

fn suite() -> Vec<StabilityInstance> {
    vec![
        binary_knapsack_cover(),
        mixed_integer_general(),
        equality_implied_bounds(),
        symmetric_packing_cover(),
        infeasible_parity_instance(),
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
                let expected = support::to_facade_rational(&objectives[0]);
                assert_eq!(
                    opt.objective(),
                    &expected,
                    "{}: baseline objective differs from brute-force oracle",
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
                got_opt.objective(),
                base_opt.objective(),
                "{label}: exact objective mismatch"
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
                report.objectives.first(),
                Some(base_opt.objective()),
                "{label}: original-model evaluated objective mismatch"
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
    ablation: &AblationOverrides,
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
    ];

    for inst in &selected {
        let (built, baseline) = solve_and_verify_baseline(inst);

        for rule in PresolveRuleId::ALL {
            let mut ablation = AblationOverrides::new();
            ablation.disable(ComponentId::Presolve(rule));
            let label = format!("{}_disable_presolve_{rule}", inst.name);
            check_ablation_case(&label, &built, &baseline, &ablation);
        }

        let mut all_off = AblationOverrides::new();
        for rule in PresolveRuleId::ALL {
            all_off.disable(ComponentId::Presolve(rule));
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
    ];

    for inst in &selected {
        let (built, baseline) = solve_and_verify_baseline(inst);

        for family in CutFamily::ALL {
            let mut ablation = AblationOverrides::new();
            ablation.disable(ComponentId::Cut(family));
            let label = format!("{}_disable_cut_{family}", inst.name);
            check_ablation_case(&label, &built, &baseline, &ablation);
        }

        let mut all_off = AblationOverrides::new();
        for family in CutFamily::ALL {
            all_off.disable(ComponentId::Cut(family));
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
    ];

    for inst in &selected {
        let (built, baseline) = solve_and_verify_baseline(inst);

        for heur in HeurRuleId::ALL {
            let mut ablation = AblationOverrides::new();
            ablation.disable(ComponentId::Heur(heur));
            let label = format!("{}_disable_heur_{heur}", inst.name);
            check_ablation_case(&label, &built, &baseline, &ablation);
        }

        let mut all_off = AblationOverrides::new();
        for heur in HeurRuleId::ALL {
            all_off.disable(ComponentId::Heur(heur));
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

    for sym in SymmetryKind::ALL {
        let mut ablation = AblationOverrides::new();
        ablation.disable(ComponentId::Symmetry(sym));
        check_ablation_case(
            &format!("{}_disable_sym_{sym}", inst.name),
            &built,
            &baseline,
            &ablation,
        );
    }

    let mut scaled = AblationOverrides::new();
    for rule in PresolveRuleId::ALL {
        scaled.set_scale(ComponentId::Presolve(rule), 250);
    }
    for family in CutFamily::ALL {
        scaled.set_scale(ComponentId::Cut(family), 250);
    }
    for heur in HeurRuleId::ALL {
        scaled.set_scale(ComponentId::Heur(heur), 250);
    }
    for sym in SymmetryKind::ALL {
        scaled.set_scale(ComponentId::Symmetry(sym), 0);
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
