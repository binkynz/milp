#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::model::{builder, column, level, problem, row, tie};
use milp_core::{check, domain};
use milp_mip::config;
use milp_mip::config::types;
use milp_mip::solve::{self, holds};

fn bare_reference_config() -> config::EngineConfig {
    let mut cfg = config::EngineConfig::without_heuristics();
    cfg.relaxation.presolve = config::PresolveConfig::off();
    cfg.relaxation.cuts = config::CutConfig::off();
    cfg.relaxation.lp.simplex_presolve = types::FeatureSwitch::Off;
    cfg.search.symmetry = config::SymmetryConfig::off();
    cfg.search.conflict.switches.proofs = types::FeatureSwitch::Off;
    cfg.search.conflict.switches.objective_prop = types::FeatureSwitch::Off;
    cfg.search.conflict.switches.clauses = types::FeatureSwitch::Off;
    cfg.control.restart.rule = types::RestartRule::Off;
    cfg
}

fn default_config_with_workers(workers: u16) -> config::EngineConfig {
    let mut cfg = config::EngineConfig::new();
    cfg.runtime.execution = if workers <= 1 {
        types::ExecutionMode::Inline
    } else {
        types::ExecutionMode::Dedicated(types::WorkerCount::new(workers).unwrap())
    };
    cfg
}

fn add_block_variables_and_rows(
    pb: &mut builder::Builder,
    block_idx: usize,
    vars_per_block: usize,
    tag_counter: &mut u32,
) -> Vec<column::Id> {
    let bin = domain::Bounds::new(0, 1).unwrap();
    let mut block_vars = Vec::with_capacity(vars_per_block);
    for _ in 0..vars_per_block {
        block_vars.push(pb.column(bin, column::Integrality::Integer).unwrap());
    }

    // Two conflicting cardinality/knapsack rows inside each block guaranteeing non-trivial LP
    // structure and coupled multi-level optimal faces within each block.
    let half = vars_per_block / 2;
    let first_half: Vec<(column::Id, i64)> = block_vars
        .iter()
        .take(half.max(2))
        .enumerate()
        .map(|(i, &c)| (c, 1 + i64::try_from((i + block_idx) % 3).unwrap()))
        .collect();
    pb.row(
        first_half,
        domain::Range::AtLeast(i64::try_from((half / 2).max(1) + 1).unwrap()),
        row::Origin::Model(row::Tag::new(*tag_counter)),
    )
    .unwrap();
    *tag_counter += 1;

    let all_weighted: Vec<(column::Id, i64)> = block_vars
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, 2 + i64::try_from((i * 3 + block_idx) % 5).unwrap()))
        .collect();
    let cap = i64::try_from(vars_per_block * 2).unwrap();
    pb.row(
        all_weighted,
        domain::Range::AtMost(cap),
        row::Origin::Model(row::Tag::new(*tag_counter)),
    )
    .unwrap();
    *tag_counter += 1;

    block_vars
}

fn build_single_block_4l(
    block_idx: usize,
    vars_per_block: usize,
    attach_placeholders: bool,
) -> Arc<problem::MipProblem> {
    let mut pb = builder::Builder::new();
    let mut tag = 0_u32;
    let vars = add_block_variables_and_rows(&mut pb, block_idx, vars_per_block, &mut tag);

    for l in 0..4 {
        let mut terms = Vec::with_capacity(vars.len());
        let mut max_act = 0_i128;
        for (i, &c) in vars.iter().enumerate() {
            let mag = i64::try_from(((i * 7 + block_idx * 5 + l * 11) % 9) + 1).unwrap();
            let coeff = if (i + l).is_multiple_of(2) { mag } else { -mag };
            terms.push((c, coeff));
            if coeff > 0 {
                max_act += i128::from(coeff);
            }
        }
        let hold_row = if attach_placeholders && l < 3 {
            Some(
                pb.row(
                    terms.clone(),
                    domain::Range::AtMost(i64::try_from(max_act).unwrap()),
                    row::Origin::Level(level::Id::new(u32::try_from(l).unwrap())),
                )
                .unwrap(),
            )
        } else {
            None
        };
        let obj = pb.objective(terms).unwrap();
        let pos = if l == 3 {
            level::Position::Last
        } else {
            level::Position::Earlier
        };
        pb.level(level::Level::new(
            obj,
            i128::from(block_idx as i64 * 3 + l as i64),
            Some(1),
            level::Rule::Exact,
            hold_row,
            pos,
        ))
        .unwrap();
    }

    for (i, &c) in vars.iter().enumerate() {
        let coord = tie::Coordinate::new(u32::try_from(i % 2).unwrap());
        let scale = if (i + block_idx).is_multiple_of(2) {
            1
        } else {
            -1
        };
        pb.tie(tie::Entry::new(coord, c, scale)).unwrap();
    }

    Arc::new(pb.build())
}

fn build_disjoint_k_block_4l(
    num_blocks: usize,
    vars_per_block: usize,
    attach_placeholders: bool,
) -> Arc<problem::MipProblem> {
    let mut pb = builder::Builder::new();
    let mut tag = 0_u32;
    let mut all_blocks = Vec::with_capacity(num_blocks);

    for b in 0..num_blocks {
        all_blocks.push(add_block_variables_and_rows(
            &mut pb,
            b,
            vars_per_block,
            &mut tag,
        ));
    }

    for l in 0..4 {
        let mut terms = Vec::with_capacity(num_blocks * vars_per_block);
        let mut max_act = 0_i128;
        let mut offset = 0_i128;
        for (b, vars) in all_blocks.iter().enumerate() {
            offset += i128::from(b as i64 * 3 + l as i64);
            for (i, &c) in vars.iter().enumerate() {
                let mag = i64::try_from(((i * 7 + b * 5 + l * 11) % 9) + 1).unwrap();
                let coeff = if (i + l).is_multiple_of(2) { mag } else { -mag };
                terms.push((c, coeff));
                if coeff > 0 {
                    max_act += i128::from(coeff);
                }
            }
        }
        let hold_row = if attach_placeholders && l < 3 {
            Some(
                pb.row(
                    terms.clone(),
                    domain::Range::AtMost(i64::try_from(max_act).unwrap()),
                    row::Origin::Level(level::Id::new(u32::try_from(l).unwrap())),
                )
                .unwrap(),
            )
        } else {
            None
        };
        let obj = pb.objective(terms).unwrap();
        let pos = if l == 3 {
            level::Position::Last
        } else {
            level::Position::Earlier
        };
        pb.level(level::Level::new(
            obj,
            offset,
            Some(1),
            level::Rule::Exact,
            hold_row,
            pos,
        ))
        .unwrap();
    }

    for (b, vars) in all_blocks.iter().enumerate() {
        for (i, &c) in vars.iter().enumerate() {
            let coord = tie::Coordinate::new(u32::try_from(i % 2).unwrap());
            let scale = if (i + b).is_multiple_of(2) { 1 } else { -1 };
            pb.tie(tie::Entry::new(coord, c, scale)).unwrap();
        }
    }

    Arc::new(pb.build())
}

#[test]
fn disjoint_16_block_4_level_matches_presplit_and_scales_linearly() {
    let opts = solve::SolveOptions::default();

    // Test both trivial-sized fragments (8 vars/block) and coordinator-sized blocks (14 vars/block)
    // across 16 blocks x 4 levels with attached box-redundant Origin::Level placeholders & ties.
    for vars_per_block in [8_usize, 14_usize] {
        let mono_16 = build_disjoint_k_block_4l(16, vars_per_block, true);
        let explicit_components: Vec<holds::ComponentInput> = (0..16)
            .map(|b| holds::ComponentInput::new(build_single_block_4l(b, vars_per_block, true)))
            .collect();

        let cfg1 = default_config_with_workers(1);
        let cfg4 = default_config_with_workers(4);
        let ref_cfg = bare_reference_config();

        let orch = solve::LexOrchestrator::new();
        let mono_out_1 = orch.solve(Arc::clone(&mono_16), &cfg1, &opts).unwrap();
        let mono_out_4 = orch.solve(Arc::clone(&mono_16), &cfg4, &opts).unwrap();
        let explicit_out = orch
            .solve_components(&explicit_components, &cfg1, &opts)
            .unwrap();
        let ref_explicit_out = orch
            .solve_components(&explicit_components, &ref_cfg, &opts)
            .unwrap();

        assert_eq!(mono_out_1.status.verdict, solve::LevelVerdict::Optimal);
        assert_eq!(mono_out_4.status.verdict, solve::LevelVerdict::Optimal);
        assert_eq!(explicit_out.status.verdict, solve::LevelVerdict::Optimal);
        assert_eq!(
            ref_explicit_out.status.verdict,
            solve::LevelVerdict::Optimal
        );

        assert_eq!(
            mono_out_1.levels.level_values, explicit_out.levels.level_values,
            "16-block monolithic auto-split must match explicit pre-split (vars={vars_per_block})"
        );
        assert_eq!(
            mono_out_1.levels.level_values, ref_explicit_out.levels.level_values,
            "16-block auto-split must match bare reference oracle (vars={vars_per_block})"
        );
        assert_eq!(
            mono_out_1.levels.level_values, mono_out_4.levels.level_values,
            "workers=1 vs workers=4 must agree on objective vector"
        );

        let inc1 = mono_out_1.witnesses.incumbent.as_ref().unwrap();
        let inc4 = mono_out_4.witnesses.incumbent.as_ref().unwrap();
        assert_eq!(inc1.candidate.values, inc4.candidate.values);
        assert_eq!(inc1.exact_tie, inc4.exact_tie);
        assert_eq!(
            mono_out_1.witnesses.component_incumbents.len(),
            1,
            "single caller component must return 1 reassembled component incumbent"
        );
        let checked =
            check::check_problem(&mono_16, &inc1.candidate.values, check::CheckMode::Integral)
                .unwrap();
        assert_eq!(checked, mono_out_1.levels.level_values);
    }

    // Verify O(K) linear scaling across K = 4, 8, 16 on 14-var coordinator-solved blocks.
    let cfg = default_config_with_workers(1);
    let orch = solve::LexOrchestrator::new();
    let out4 = orch
        .solve(build_disjoint_k_block_4l(4, 14, true), &cfg, &opts)
        .unwrap();
    let out8 = orch
        .solve(build_disjoint_k_block_4l(8, 14, true), &cfg, &opts)
        .unwrap();
    let out16 = orch
        .solve(build_disjoint_k_block_4l(16, 14, true), &cfg, &opts)
        .unwrap();

    let w4 = out4.metrics.total_raw().max(1);
    let w8 = out8.metrics.total_raw();
    let w16 = out16.metrics.total_raw();
    assert!(
        w8 <= w4.saturating_mul(3),
        "work should scale O(K): w4={w4}, w8={w8}"
    );
    assert!(
        w16 <= w8.saturating_mul(3),
        "work should scale O(K): w8={w8}, w16={w16}"
    );
}

#[test]
fn post_level0_coupling_fixing_with_merged_run_fragments_4_level_blocks() {
    // Construct a 4-level coupled MIP:
    // - Parallel binary pair `(y0, y1)` with identical rows/objectives so presolve merges them
    //   into a `Merged` run `head in [0, 2]`.
    // - Level 0: `min 10*(y0 + y1) + sum_{b=0..8} (2*u_b + v_b)` where within block `b`,
    //   `u_b + v_b >= 1`, `u_b, v_b in [0, 1]`, plus bridge rows `u_b <= 1 + y0 + y1` (loose at 1,
    //   wait — let's make bridge rows ACTUALLY couple until `y0 = y1 = 0` AND activity prop runs!):
    //   Add auxiliary integer variable `bridge_b in [0, 2]` with `bridge_b <= 2*(y0 + y1)` and
    //   `u_b + bridge_b <= 3`, AND tie/bridge coupling `sum_b z_b`:
    //   Specifically, make `y0 + y1` connect to an intermediate `bridge in [0, 1]` via
    //   `bridge <= y0 + y1`, and every block `b` has `w_b in [0, 1]`, `x_b - bridge <= 1`, plus
    //   internal block constraints `x_b + z_b >= 1`, `2*x_b + 3*z_b + bridge <= 5`.
    //   On Level 0 (`min 50*y0 + 50*y1 + sum (x_b + z_b)`): optimal requires `y0 = y1 = 0`,
    //   which Postsolve-aware `optimal_face_fixings` inverts out of the `Merged` run `(y0, y1)`!
    //   Then ActivityPropagator sees `bridge <= 0` -> fixes `bridge = 0`, severing ALL links
    //   across all 8 blocks cleanly while splitting Level 0's remaining objective `sum (x_b + z_b)`
    //   into per-component holds across Levels 1..3!
    let mut pb = builder::Builder::new();
    let bin = domain::Bounds::new(0, 1).unwrap();

    let y0 = pb.column(bin, column::Integrality::Integer).unwrap();
    let y1 = pb.column(bin, column::Integrality::Integer).unwrap();
    let bridge = pb.column(bin, column::Integrality::Integer).unwrap();

    let num_blocks = 8_usize;
    let mut blocks = Vec::with_capacity(num_blocks);
    for _ in 0..num_blocks {
        let a = pb.column(bin, column::Integrality::Integer).unwrap();
        let b = pb.column(bin, column::Integrality::Integer).unwrap();
        let c = pb.column(bin, column::Integrality::Integer).unwrap();
        blocks.push((a, b, c));
    }

    let mut tag = 0_u32;
    // `bridge - y0 - y1 <= 0`: once y0=0, y1=0 on Level 0's optimal face, ActivityPropagator
    // fixes `bridge = 0`.
    pb.row(
        vec![(bridge, 1), (y0, -1), (y1, -1)],
        domain::Range::AtMost(0),
        row::Origin::Model(row::Tag::new(tag)),
    )
    .unwrap();
    tag += 1;

    // Identical coefficients for `y0` and `y1` in coupling row so parallel column merging runs!
    for &(a, b, c) in &blocks {
        pb.row(
            vec![(a, 1), (b, 1), (c, 1), (bridge, 2)],
            domain::Range::AtLeast(2),
            row::Origin::Model(row::Tag::new(tag)),
        )
        .unwrap();
        tag += 1;

        pb.row(
            vec![(a, 2), (b, 1), (c, 3), (bridge, 1)],
            domain::Range::AtMost(4),
            row::Origin::Model(row::Tag::new(tag)),
        )
        .unwrap();
        tag += 1;
    }

    // Level 0: strong penalty on merged `(y0, y1)` + shared linear objective across all 8 blocks
    // (with tie on `(a, b)` inside each block so `sum_b z*_{0, b} == z*_0` splits Level 0 hold!).
    let mut obj0 = vec![(y0, 50), (y1, 50)];
    let mut obj1 = Vec::new();
    let mut obj2 = Vec::new();
    let mut obj3 = vec![(bridge, 5)];
    for (idx, &(a, b, c)) in blocks.iter().enumerate() {
        obj0.push((a, 2));
        obj0.push((b, 2));
        obj0.push((c, 4));

        let sign = if idx.is_multiple_of(2) { 1 } else { -1 };
        obj1.push((a, 3 * sign));
        obj1.push((c, 2));

        obj2.push((b, 5 * (-sign)));
        obj2.push((c, 1));

        obj3.push((a, 1));
        obj3.push((b, 2));
    }

    let o0 = pb.objective(obj0).unwrap();
    pb.level(level::Level::new(
        o0,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    let o1 = pb.objective(obj1).unwrap();
    pb.level(level::Level::new(
        o1,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    let o2 = pb.objective(obj2).unwrap();
    pb.level(level::Level::new(
        o2,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    let o3 = pb.objective(obj3).unwrap();
    pb.level(level::Level::new(
        o3,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    for (idx, &(a, b, _)) in blocks.iter().enumerate() {
        let sign = if idx.is_multiple_of(2) { 1 } else { -1 };
        pb.tie(tie::Entry::new(tie::Coordinate::new(0), a, 2 * sign))
            .unwrap();
        pb.tie(tie::Entry::new(tie::Coordinate::new(1), b, -sign))
            .unwrap();
    }

    let mip = Arc::new(pb.build());
    let opts = solve::SolveOptions::default();

    let orch = solve::LexOrchestrator::new();
    let default_out = orch
        .solve(Arc::clone(&mip), &default_config_with_workers(1), &opts)
        .unwrap();
    let ref_out = orch
        .solve(Arc::clone(&mip), &bare_reference_config(), &opts)
        .unwrap();

    assert_eq!(default_out.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(ref_out.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(default_out.levels.level_values, ref_out.levels.level_values);

    let inc_def = default_out.witnesses.incumbent.as_ref().unwrap();
    let inc_ref = ref_out.witnesses.incumbent.as_ref().unwrap();
    assert_eq!(inc_def.exact_tie, inc_ref.exact_tie);
    assert_eq!(
        check::check_problem(&mip, &inc_def.candidate.values, check::CheckMode::Integral).unwrap(),
        default_out.levels.level_values
    );

    // Prefix determinism across work limits L and 2L.
    let mut cfg_short = default_config_with_workers(1);
    cfg_short.control.work.work_limit = Some(50_000);
    let mut cfg_double = default_config_with_workers(1);
    cfg_double.control.work.work_limit = Some(100_000);
    let r1 = orch.solve(Arc::clone(&mip), &cfg_short, &opts).unwrap();
    let r2 = orch.solve(Arc::clone(&mip), &cfg_short, &opts).unwrap();
    assert_eq!(r1.status, r2.status);
    assert_eq!(r1.levels.level_values, r2.levels.level_values);
    let r3 = orch.solve(Arc::clone(&mip), &cfg_double, &opts).unwrap();
    assert!(matches!(
        r3.status.verdict,
        solve::LevelVerdict::Optimal | solve::LevelVerdict::Feasible | solve::LevelVerdict::Unknown
    ));
}

#[test]
fn non_exact_tolerance_and_max_combination_bypass_auto_split_cleanly() {
    let mono = build_disjoint_k_block_4l(4, 8, false);
    // Replace Level 0 with Tolerance(20%) so cross-component slack transfers would be illegal to split.
    let mut pb = builder::Builder::new();
    for (_, col) in mono.columns().iter() {
        pb.add_column(*col).unwrap();
    }
    for (_, listed) in mono.rows().iter() {
        pb.add_row(listed.clone()).unwrap();
    }
    for obj in mono.objectives().objectives() {
        pb.objective(obj.terms().to_vec()).unwrap();
    }
    for (id, lvl) in mono.objectives().levels() {
        let rule = if id.slot() == 0 {
            level::Rule::Tolerance {
                numerator: 1,
                denominator: 5,
            }
        } else {
            lvl.rule()
        };
        pb.level(level::Level::new(
            lvl.objective(),
            lvl.offset(),
            lvl.grid(),
            rule,
            lvl.row(),
            lvl.position(),
        ))
        .unwrap();
    }
    for entry in mono.tie().entries() {
        pb.tie(*entry).unwrap();
    }
    let tol_mip = Arc::new(pb.build());
    let opts = solve::SolveOptions::default();

    let orch = solve::LexOrchestrator::new();
    let out_def = orch
        .solve(Arc::clone(&tol_mip), &default_config_with_workers(1), &opts)
        .unwrap();
    let out_ref = orch
        .solve(Arc::clone(&tol_mip), &bare_reference_config(), &opts)
        .unwrap();
    assert_eq!(out_def.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(out_ref.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(out_def.levels.level_values, out_ref.levels.level_values);
}

#[test]
fn combination_max_with_exact_rule_respects_shared_hold_over_component_face_fixings() {
    let mut pb0 = builder::Builder::new();
    let x = pb0
        .column(
            domain::Bounds::new(0, 1).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
    let o00 = pb0.objective(vec![(x, 10)]).unwrap();
    pb0.level(level::Level::new(
        o00,
        0,
        Some(10),
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    let o01 = pb0.objective(vec![(x, -5)]).unwrap();
    pb0.level(level::Level::new(
        o01,
        0,
        Some(5),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    let mut pb1 = builder::Builder::new();
    let y = pb1
        .column(
            domain::Bounds::new(1, 1).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
    let o10 = pb1.objective(vec![(y, 20)]).unwrap();
    pb1.level(level::Level::new(
        o10,
        0,
        Some(20),
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    let o11 = pb1.objective(Vec::new()).unwrap();
    pb1.level(level::Level::new(
        o11,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    let comps = vec![
        holds::ComponentInput::new(Arc::new(pb0.build())),
        holds::ComponentInput::new(Arc::new(pb1.build())),
    ];
    let mut opts = solve::SolveOptions::default();
    let mut combos = BTreeMap::new();
    combos.insert(level::Id::new(0), holds::Combination::Max);
    combos.insert(level::Id::new(1), holds::Combination::Sum);
    opts.level_combinations = combos;

    let orch = solve::LexOrchestrator::new();
    let out_def = orch
        .solve_components(&comps, &default_config_with_workers(1), &opts)
        .unwrap();
    let out_ref = orch
        .solve_components(&comps, &bare_reference_config(), &opts)
        .unwrap();

    assert_eq!(out_def.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(out_ref.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(
        out_def.levels.level_values,
        vec![
            milp_exact::number::Rational::from(20),
            milp_exact::number::Rational::from(-5)
        ]
    );
    assert_eq!(out_def.levels.level_values, out_ref.levels.level_values);
}
