#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use milp_core::clock;
use milp_core::domain;
use milp_core::model::{builder, column, level, problem, row, tie};
use milp_exact::number;
#[cfg(feature = "vipr")]
use milp_format::vipr as format_vipr;
use milp_mip::config;
use milp_mip::config::types;
use milp_mip::solve;

fn build_symmetric_pigeonhole(n: usize) -> Arc<problem::MipProblem> {
    let mut mb = builder::Builder::new();
    let unit = domain::Bounds::new(0, 1).unwrap();
    let mut cols = Vec::with_capacity(n);
    for _ in 0..n {
        cols.push(mb.column(unit, column::Integrality::Integer).unwrap());
    }
    let rhs = i64::try_from(n + 1).unwrap();
    mb.row(
        cols.iter().map(|&c| (c, 2)).collect(),
        domain::Range::AtMost(rhs),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    let obj_terms: Vec<(column::Id, i64)> = cols.iter().map(|&c| (c, -1)).collect();
    let obj = mb.objective(obj_terms).unwrap();
    mb.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    Arc::new(mb.build())
}

fn build_root_solved_symmetric(n: usize) -> Arc<problem::MipProblem> {
    let mut mb = builder::Builder::new();
    let unit = domain::Bounds::new(0, 1).unwrap();
    let mut cols = Vec::with_capacity(n);
    for _ in 0..n {
        cols.push(mb.column(unit, column::Integrality::Integer).unwrap());
    }
    mb.row(
        cols.iter().map(|&c| (c, 1)).collect(),
        domain::Range::AtMost(3),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    let obj_terms: Vec<(column::Id, i64)> = cols.iter().map(|&c| (c, -1)).collect();
    let obj = mb.objective(obj_terms).unwrap();
    mb.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    Arc::new(mb.build())
}

#[test]
fn first_branch_pays_zero_detection_cost_at_root_and_prunes_symmetric_branches() {
    let root_prob = build_root_solved_symmetric(6);
    let root_on = solve::solve(Arc::clone(&root_prob), &config::EngineConfig::default()).unwrap();
    let mut root_off_cfg = config::EngineConfig::default();
    root_off_cfg.search.symmetry = config::SymmetryConfig::off();
    let root_off = solve::solve(Arc::clone(&root_prob), &root_off_cfg).unwrap();
    assert_eq!(root_on.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(root_on.metrics.nodes_processed(), 0);
    assert_eq!(root_on.metrics.total_raw(), root_off.metrics.total_raw());
    assert_eq!(
        root_on
            .metrics
            .work
            .global_clock
            .stats()
            .get(clock::CounterFamily::Detection),
        root_off
            .metrics
            .work
            .global_clock
            .stats()
            .get(clock::CounterFamily::Detection),
    );

    let mut root_nopres_cfg = config::EngineConfig::default();
    root_nopres_cfg.relaxation.presolve = config::PresolveConfig::off();
    let root_nopres = solve::solve(root_prob, &root_nopres_cfg).unwrap();
    assert_eq!(root_nopres.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(
        root_nopres
            .metrics
            .work
            .global_clock
            .stats()
            .get(clock::CounterFamily::Detection),
        0
    );

    // Pure branch-and-bound on symmetric fractional knapsack without cuts/heuristics/presolve:
    // symmetry breaking solves with strictly fewer nodes and identical exact optimum (-4 for n=8).
    let branch_prob = build_symmetric_pigeonhole(8);
    let mut off_cfg = config::EngineConfig::without_heuristics();
    off_cfg.relaxation.presolve = config::PresolveConfig::off();
    off_cfg.relaxation.cuts = config::CutConfig::off();
    off_cfg.search.symmetry = config::SymmetryConfig::off();
    let off_res = solve::solve(Arc::clone(&branch_prob), &off_cfg).unwrap();
    assert_eq!(off_res.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(
        off_res.levels.level_values.first(),
        Some(&number::Rational::from(-4_i64))
    );
    assert_eq!(
        off_res
            .metrics
            .work
            .global_clock
            .stats()
            .get(clock::CounterFamily::Detection),
        0
    );

    let mut orbitopal_cfg = off_cfg;
    orbitopal_cfg.search.symmetry = config::SymmetryConfig::default();
    let orb_res = solve::solve(Arc::clone(&branch_prob), &orbitopal_cfg).unwrap();
    assert_eq!(orb_res.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(orb_res.levels.level_values, off_res.levels.level_values);
    assert!(
        orb_res
            .metrics
            .work
            .global_clock
            .stats()
            .get(clock::CounterFamily::Detection)
            > 0,
        "off_proc={}, off_branch={}, orb_proc={}, orb_branch={}, raw={}",
        off_res.metrics.nodes_processed(),
        off_res.metrics.nodes_branched(),
        orb_res.metrics.nodes_processed(),
        orb_res.metrics.nodes_branched(),
        orb_res.metrics.total_raw(),
    );
    assert!(orb_res.metrics.nodes_processed() < off_res.metrics.nodes_processed());

    let mut lex_cfg = off_cfg;
    let mut lex_sym = config::SymmetryConfig::default();
    lex_sym.orbitopal = types::FeatureSwitch::Off;
    lex_sym.lex = types::FeatureSwitch::On;
    lex_sym.orbital = types::FeatureSwitch::Off;
    lex_cfg.search.symmetry = lex_sym;
    let lex_res = solve::solve(Arc::clone(&branch_prob), &lex_cfg).unwrap();
    assert_eq!(lex_res.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(lex_res.levels.level_values, off_res.levels.level_values);
    assert!(lex_res.metrics.nodes_processed() < off_res.metrics.nodes_processed());

    let mut orbital_cfg = off_cfg;
    let mut orbital_sym = config::SymmetryConfig::default();
    orbital_sym.orbitopal = types::FeatureSwitch::Off;
    orbital_sym.lex = types::FeatureSwitch::Off;
    orbital_sym.orbital = types::FeatureSwitch::On;
    orbital_cfg.search.symmetry = orbital_sym;
    let dyn_res = solve::solve(Arc::clone(&branch_prob), &orbital_cfg).unwrap();
    assert_eq!(dyn_res.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(dyn_res.levels.level_values, off_res.levels.level_values);
    assert!(dyn_res.metrics.nodes_processed() <= off_res.metrics.nodes_processed());
}

#[test]
fn tie_permuting_and_conflict_clauses_preserve_exact_tie_winner() {
    let mut mb = builder::Builder::new();
    let unit = domain::Bounds::new(0, 1).unwrap();
    let x0 = mb.column(unit, column::Integrality::Integer).unwrap();
    let x1 = mb.column(unit, column::Integrality::Integer).unwrap();
    let y0 = mb.column(unit, column::Integrality::Integer).unwrap();
    let y1 = mb.column(unit, column::Integrality::Integer).unwrap();
    mb.row(
        vec![(x0, 2), (x1, 2), (y0, 2), (y1, 2)],
        domain::Range::AtMost(3),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    mb.row(
        vec![(x0, 1), (x1, 1)],
        domain::Range::Equal(1),
        row::Origin::Model(row::Tag::new(1)),
    )
    .unwrap();
    mb.tie(tie::Entry::new(tie::Coordinate::new(0), x0, -1))
        .unwrap();
    mb.tie(tie::Entry::new(tie::Coordinate::new(1), x1, -1))
        .unwrap();
    let obj = mb
        .objective(vec![(x0, -1), (x1, -1), (y0, -1), (y1, -1)])
        .unwrap();
    mb.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let prob = Arc::new(mb.build());

    let mut cfg = config::EngineConfig::default();
    cfg.relaxation.presolve = config::PresolveConfig::off();
    cfg.search.conflict.switches.clauses = types::FeatureSwitch::On;

    let res = solve::solve(Arc::clone(&prob), &cfg).unwrap();
    assert_eq!(res.status.verdict, solve::LevelVerdict::Optimal);
    let inc = res.witnesses.incumbent.as_ref().unwrap();
    // Best objective is -1 (x0+x1=1, y0+y1=0), and maximizing T = (-x0, -x1) picks x0=0, x1=1.
    assert_eq!(
        inc.candidate.values.get(x0.slot()),
        Some(&number::Rational::from(0_i64))
    );
    assert_eq!(
        inc.candidate.values.get(x1.slot()),
        Some(&number::Rational::from(1_i64))
    );
}

#[test]
fn restart_root_and_prefix_determinism_hold_under_symmetry() {
    let prob = build_symmetric_pigeonhole(10);
    let mut cfg = config::EngineConfig::without_heuristics();
    cfg.relaxation.cuts = config::CutConfig::off();
    cfg.control.restart.rule = types::RestartRule::Bounded {
        max_restarts: 2,
        cooldown_nodes: 2,
        min_fixings: 1,
    };
    cfg.control.restart.scope = types::RestartScope::RestartRoot;
    cfg.search.symmetry.detection_point = types::SymmetryDetectionPoint::FirstBranch;

    let r1 = solve::solve(Arc::clone(&prob), &cfg).unwrap();
    let r2 = solve::solve(Arc::clone(&prob), &cfg).unwrap();
    assert_eq!(r1.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(
        r1.levels.level_values.first(),
        Some(&number::Rational::from(-5_i64))
    );
    assert_eq!(r1.metrics.nodes_processed(), r2.metrics.nodes_processed());
    assert_eq!(r1.metrics.total_raw(), r2.metrics.total_raw());

    let mut par_cfg = config::EngineConfig::without_heuristics().with_execution(
        types::ExecutionMode::Dedicated(types::WorkerCount::new(2).unwrap()),
    );
    par_cfg.relaxation.cuts = config::CutConfig::off();
    par_cfg.relaxation.presolve = config::PresolveConfig::off();
    par_cfg.control.work.slice.epoch_slice = types::PositiveWork::new(128).unwrap();

    let p1 = solve::solve(Arc::clone(&prob), &par_cfg).unwrap();
    let p2 = solve::solve(Arc::clone(&prob), &par_cfg).unwrap();
    assert_eq!(p1.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(p1.levels.level_values, p2.levels.level_values);
    assert_eq!(p1.metrics.nodes_processed(), p2.metrics.nodes_processed());
    assert_eq!(p1.metrics.total_raw(), p2.metrics.total_raw());
}

#[cfg(feature = "vipr")]
#[test]
fn certified_mode_automatically_skips_symmetry_and_emits_valid_vipr() {
    let prob = build_symmetric_pigeonhole(6);
    let mut cfg = config::EngineConfig::certified();
    // Even if a caller leaves symmetry explicitly switched On under Certified mode,
    // runtime certification must automatically skip symmetry and produce a valid VIPR proof.
    cfg.search.symmetry.enabled = types::FeatureSwitch::On;

    let res = solve::solve(Arc::clone(&prob), &cfg).unwrap();
    assert_eq!(res.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(
        res.metrics
            .work
            .global_clock
            .stats()
            .get(clock::CounterFamily::Detection),
        0
    );
    let proof_bytes = res
        .witnesses
        .vipr_proof
        .as_deref()
        .expect("certified solve must emit VIPR proof");
    let text = std::str::from_utf8(proof_bytes).unwrap();
    assert_eq!(
        format_vipr::checker::Checker::new(text).check(),
        format_vipr::checker::Verdict::Accepted
    );
}

#[test]
fn orbital_lower_direction_preserves_covering_optimum() {
    // Covering MILP `x0 + x1 + x2 + x3 >= 3`, min x0 + x1 + x2 + x3.
    // All optimal solutions have weight 3 (e.g. (0, 1, 1, 1) and (1, 1, 1, 0)).
    // Lower-directed orbital fixing must prune symmetric inferior branches without losing optimum 3.
    let mut mb = builder::Builder::new();
    let unit = domain::Bounds::new(0, 1).unwrap();
    let cols: Vec<column::Id> = (0..4)
        .map(|_| mb.column(unit, column::Integrality::Integer).unwrap())
        .collect();
    mb.row(
        cols.iter().map(|&c| (c, 1)).collect(),
        domain::Range::AtLeast(3),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    let obj = mb
        .objective(cols.iter().map(|&c| (c, 1)).collect())
        .unwrap();
    mb.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let prob = Arc::new(mb.build());

    let mut cfg = config::EngineConfig::without_heuristics();
    cfg.relaxation.cuts = config::CutConfig::off();
    cfg.relaxation.presolve = config::PresolveConfig::off();
    cfg.search.symmetry.detection_point = types::SymmetryDetectionPoint::Root;
    cfg.search.symmetry.orbitopal = types::FeatureSwitch::Off;
    cfg.search.symmetry.lex = types::FeatureSwitch::Off;
    cfg.search.symmetry.orbital = types::FeatureSwitch::On;

    let res = solve::solve(Arc::clone(&prob), &cfg).unwrap();
    assert_eq!(res.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(
        res.levels.level_values.first(),
        Some(&number::Rational::from(3_i64))
    );
}
