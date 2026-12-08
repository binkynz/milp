#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::model::{builder, column, level, problem, row, tie, value};
use milp_core::space::{hold, lazy, point};
use milp_core::{clock, domain, exec, raw, row_origin};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, solver as lp_solver};
use milp_mip::config;
use milp_mip::config::types;
use milp_mip::metrics;
use milp_mip::solve::{self, holds, pure_lp};

fn model_origin(tag: u32) -> row::Origin {
    row::Origin::Model(row::Tag::new(tag))
}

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

/// Builds a totally unimodular bipartite assignment problem (`tasks x machines`) with
/// `levels` hierarchical linear objectives. Every vertex of the LP relaxation is 0/1 integral.
fn build_bipartite_multilevel_problem(
    tasks: usize,
    machines: usize,
    machine_cap: i64,
    num_levels: usize,
) -> Arc<problem::MipProblem> {
    let mut b = builder::Builder::new();
    let mut vars: Vec<Vec<column::Id>> = Vec::with_capacity(tasks);

    for _t in 0..tasks {
        let mut row_vars = Vec::with_capacity(machines);
        for _m in 0..machines {
            row_vars.push(b.add_column(column::Column::binary().unwrap()).unwrap());
        }
        vars.push(row_vars);
    }

    for (t_idx, task_vars) in vars.iter().enumerate() {
        let terms: Vec<(column::Id, i64)> = task_vars.iter().map(|&col| (col, 1)).collect();
        b.add_row(row::Row::equal(
            terms,
            1,
            model_origin(u32::try_from(t_idx).unwrap()),
        ))
        .unwrap();
    }

    for m in 0..machines {
        let mut terms = Vec::with_capacity(tasks);
        for task_vars in &vars {
            if let Some(&col) = task_vars.get(m) {
                terms.push((col, 1));
            }
        }
        b.add_row(row::Row::at_most(
            terms,
            machine_cap,
            model_origin(u32::try_from(tasks + m).unwrap()),
        ))
        .unwrap();
    }

    for l in 0..num_levels {
        let mut terms = Vec::new();
        for (t, task_vars) in vars.iter().enumerate() {
            for (m, &col) in task_vars.iter().enumerate() {
                if (t + m + l) % 3 == 0 {
                    let weight = i64::try_from(((t * 7 + m * 11 + l * 13) % 9) + 1).unwrap();
                    let signed = if (t + l) % 2 == 0 { weight } else { -weight };
                    terms.push((col, signed));
                }
            }
        }
        let obj = b.objective(terms).unwrap();
        let pos = if l + 1 == num_levels {
            level::Position::Last
        } else {
            level::Position::Earlier
        };
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            pos,
        ))
        .unwrap();
    }

    for (idx, &col) in vars.iter().flatten().enumerate() {
        let coeff = i64::try_from((idx % 5) + 1).unwrap();
        b.tie(tie::Entry::new(tie::Coordinate::new(0), col, coeff))
            .unwrap();
    }

    Arc::new(b.build())
}

#[test]
fn l8_lp_integral_hierarchy_exits_fast_with_linear_work() {
    let prob = build_bipartite_multilevel_problem(12, 4, 4, 8);
    let mut cfg = config::EngineConfig::new();
    // Keep LP integral at root without aggressive presolve folding the tiny demo away, while
    // leaving cuts and heuristics enabled so zero cut/heuristic work tests fast exit genuinely.
    cfg.relaxation.presolve = config::PresolveConfig::off();

    let out = solve::LexOrchestrator::new()
        .solve(Arc::clone(&prob), &cfg, &solve::SolveOptions::new())
        .unwrap();
    let ref_out = solve::LexOrchestrator::new()
        .solve(
            Arc::clone(&prob),
            &bare_reference_config(),
            &solve::SolveOptions::new(),
        )
        .unwrap();

    assert_eq!(out.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(out.levels.records.len(), 8);
    assert_eq!(out.levels.level_values, ref_out.levels.level_values);

    let level0_lp_raw = out
        .levels
        .records
        .first()
        .unwrap()
        .metrics
        .phase_raw(metrics::Phase::RootLp);
    assert!(
        level0_lp_raw > 0,
        "level 0 should perform non-trivial simplex work"
    );
    let total_raw = out.metrics.total_raw();
    assert!(
        total_raw <= 10 * level0_lp_raw + 32_768,
        "expected O(L * LP) scaling: total_raw={total_raw}, level0_lp_raw={level0_lp_raw}"
    );

    for (idx, rec) in out.levels.records.iter().enumerate() {
        assert_eq!(rec.status.verdict, solve::LevelVerdict::Optimal);
        assert_eq!(
            rec.metrics.phase_raw(metrics::Phase::RootCuts),
            0,
            "level {idx} ran root cuts on integral root LP"
        );
        assert_eq!(
            rec.metrics.phase_raw(metrics::Phase::RootHeuristics),
            0,
            "level {idx} ran root heuristics on integral root LP"
        );
        assert_eq!(
            rec.metrics.nodes_processed(),
            0,
            "level {idx} opened search nodes on integral root LP"
        );
    }

    // Also verify >= 1000-column threshold skips pre-LP first-point heuristics when an incumbent
    // is carried into trailing levels.
    let large_prob = build_bipartite_multilevel_problem(256, 4, 80, 4);
    assert!(large_prob.columns().len() >= 1_000);
    let large_out = solve::LexOrchestrator::new()
        .solve(Arc::clone(&large_prob), &cfg, &solve::SolveOptions::new())
        .unwrap();
    let large_ref = solve::LexOrchestrator::new()
        .solve(
            Arc::clone(&large_prob),
            &bare_reference_config(),
            &solve::SolveOptions::new(),
        )
        .unwrap();
    assert_eq!(large_out.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(large_out.levels.level_values, large_ref.levels.level_values);
    for (idx, rec) in large_out.levels.records.iter().enumerate().skip(1) {
        assert_eq!(rec.status.verdict, solve::LevelVerdict::Optimal);
        assert_eq!(
            rec.metrics.phase_raw(metrics::Phase::RootCuts),
            0,
            "large level {idx} ran root cuts"
        );
        assert_eq!(
            rec.metrics.phase_raw(metrics::Phase::RootHeuristics),
            0,
            "large level {idx} ran root heuristics despite carried incumbent"
        );
        assert_eq!(
            rec.metrics.nodes_processed(),
            0,
            "large level {idx} opened search nodes"
        );
    }

    // Also verify default full configuration (presolve + cuts + heuristics enabled) preserves
    // zero cuts, zero heuristics, zero nodes across trailing levels on the L = 8 hierarchy.
    let def_cfg = config::EngineConfig::new();
    let def_l8 = solve::LexOrchestrator::new()
        .solve(Arc::clone(&prob), &def_cfg, &solve::SolveOptions::new())
        .unwrap();
    assert_eq!(def_l8.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(def_l8.levels.level_values, ref_out.levels.level_values);
    for (idx, rec) in def_l8.levels.records.iter().enumerate() {
        assert_eq!(rec.status.verdict, solve::LevelVerdict::Optimal);
        assert_eq!(
            rec.metrics.phase_raw(metrics::Phase::RootCuts),
            0,
            "default level {idx}"
        );
        assert_eq!(
            rec.metrics.phase_raw(metrics::Phase::RootHeuristics),
            0,
            "default level {idx}"
        );
        assert_eq!(rec.metrics.nodes_processed(), 0, "default level {idx}");
    }
}

struct DummyLazyFamily {
    id: lazy::Id,
    support: Vec<column::Id>,
    owned: Vec<column::Id>,
}

impl lazy::LazyFamily for DummyLazyFamily {
    fn id(&self) -> lazy::Id {
        self.id
    }

    fn capabilities(&self) -> lazy::Capabilities {
        lazy::Capabilities::IntegralOnly
    }

    fn support(&self) -> &[column::Id] {
        &self.support
    }

    fn owned(&self) -> &[column::Id] {
        &self.owned
    }

    fn check(&self, _point: &point::Point, _meter: &mut lazy::Meter) -> lazy::Verdict {
        lazy::Verdict::Holds
    }

    fn complete(&self, point: &point::Point, _meter: &mut lazy::Meter) -> Option<point::Point> {
        Some(point.clone())
    }

    fn separate(
        &self,
        _point: &point::Relaxed,
        _out: &mut Vec<row::Row>,
        _meter: &mut lazy::Meter,
    ) {
    }

    fn locks(&self, _column: column::Id) -> Option<lazy::Locks> {
        None
    }
}

#[test]
fn fixed_integer_multilevel_pure_lp_and_safety_guards() {
    let mut b = builder::Builder::new();
    let z0 = b
        .column_domain(
            domain::Bounds::new(1, 1).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
    let z1 = b
        .column_domain(
            domain::Bounds::new(2, 2).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
    let c0 = b
        .column_domain(
            domain::Bounds::new(0, 10).unwrap(),
            column::Integrality::Continuous,
        )
        .unwrap();
    let c1 = b
        .column_domain(
            domain::Bounds::new(0, 10).unwrap(),
            column::Integrality::Continuous,
        )
        .unwrap();

    b.add_row(row::Row::at_least(
        vec![(c0, 1), (c1, 1), (z0, 2), (z1, 1)],
        7,
        model_origin(0),
    ))
    .unwrap();
    b.add_row(row::Row::at_most(
        vec![(c0, 2), (c1, 1)],
        14,
        model_origin(1),
    ))
    .unwrap();

    // Level 0: min c0 + c1 + z0 (opt = 3 + 1 = 4); tolerance 1/4 holds <= 5.
    // Level 1: min -c0 (within hold c0 + c1 + 1 <= 5 => c0 = 4, c1 = 0).
    // Level 2: empty objective + 2 constant offset (tests empty-objective hold handling).
    let o0 = b.objective(vec![(c0, 1), (c1, 1), (z0, 1)]).unwrap();
    let o1 = b.objective(vec![(c0, -1)]).unwrap();
    let o2 = b.objective(vec![]).unwrap();
    let l0 = b
        .level(level::Level::new(
            o0,
            0,
            None,
            level::Rule::Tolerance {
                numerator: 1,
                denominator: 4,
            },
            None,
            level::Position::Earlier,
        ))
        .unwrap();
    b.level(level::Level::new(
        o1,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    b.level(level::Level::new(
        o2,
        2,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    let prob = Arc::new(b.build());
    let cfg = config::EngineConfig::new();
    assert!(pure_lp::is_pure_lp(&prob, &cfg));

    // Negative guards on is_pure_lp.
    let mut cfg_off = cfg;
    cfg_off.relaxation.pure_lp = types::FeatureSwitch::Off;
    assert!(!pure_lp::is_pure_lp(&prob, &cfg_off));
    assert!(!pure_lp::is_pure_lp(
        &prob,
        &config::EngineConfig::certified()
    ));

    let mut b_int = builder::Builder::new();
    let bi = b_int.add_column(column::Column::binary().unwrap()).unwrap();
    let oi = b_int.objective(vec![(bi, 1)]).unwrap();
    b_int
        .level(level::Level::new(
            oi,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    assert!(!pure_lp::is_pure_lp(&b_int.build(), &cfg));

    let lazy_prob = Arc::new(
        problem::MipProblem::clone(prob.as_ref())
            .with_families(lazy::Families::new(vec![Arc::new(DummyLazyFamily {
                id: lazy::Id::new(0),
                support: vec![c0],
                owned: vec![],
            })]))
            .unwrap(),
    );
    assert!(!pure_lp::is_pure_lp(&lazy_prob, &cfg));

    // Multi-level fixed-integer solve agrees with pure_lp = Off and stays pure LP at every level.
    let out_on = solve::LexOrchestrator::new()
        .solve(Arc::clone(&prob), &cfg, &solve::SolveOptions::new())
        .unwrap();
    let out_off = solve::LexOrchestrator::new()
        .solve(Arc::clone(&prob), &cfg_off, &solve::SolveOptions::new())
        .unwrap();
    assert_eq!(out_on.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(out_off.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(out_on.levels.level_values, out_off.levels.level_values);
    for (idx, rec) in out_on.levels.records.iter().enumerate() {
        assert_eq!(
            rec.metrics.phase_raw(metrics::Phase::RootCuts),
            0,
            "level {idx}"
        );
        assert_eq!(
            rec.metrics.phase_raw(metrics::Phase::RootHeuristics),
            0,
            "level {idx}"
        );
        assert_eq!(rec.metrics.nodes_processed(), 0, "level {idx}");
    }

    // Empty-objective hold check: level 0 has empty objective with offset 0 (always 0).
    let mut b_empty = builder::Builder::new();
    let y = b_empty
        .column_domain(
            domain::Bounds::new(0, 5).unwrap(),
            column::Integrality::Continuous,
        )
        .unwrap();
    let oe = b_empty.objective(vec![]).unwrap();
    let oy = b_empty.objective(vec![(y, 1)]).unwrap();
    let le = b_empty
        .level(level::Level::new(
            oe,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Earlier,
        ))
        .unwrap();
    b_empty
        .level(level::Level::new(
            oy,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let prob_empty = Arc::new(b_empty.build());
    let empty_on = solve::LexOrchestrator::new()
        .solve(Arc::clone(&prob_empty), &cfg, &solve::SolveOptions::new())
        .unwrap();
    let empty_off = solve::LexOrchestrator::new()
        .solve(
            Arc::clone(&prob_empty),
            &cfg_off,
            &solve::SolveOptions::new(),
        )
        .unwrap();
    assert_eq!(empty_on.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(empty_on.levels.level_values, empty_off.levels.level_values);

    // Unlowered hold guard on direct EpochCoordinator: requesting impossible hold on level 0
    // directly via LevelSpec without lowering must NOT falsely report Optimal via pure_lp.
    let impossible_hold = hold::Hold::new(le, value::Value::from(-1));
    let l_after = level::Id::new(1);
    let direct_spec = solve::LevelSpec::from_request(
        &solve::SolveRequest::new(Arc::clone(&prob_empty), l_after)
            .with_held(vec![impossible_hold]),
        Arc::new(cfg),
        exec::Execution::Inline,
        exec::SolveId::new(1),
    );
    let direct_res = solve::EpochCoordinator::new()
        .solve_level(direct_spec, solve::LevelRuntime::new(None))
        .unwrap();
    assert_eq!(direct_res.verdict, solve::LevelVerdict::Infeasible);

    // Same for non-empty held level directly passed unlowered via LevelSpec.
    let impossible_l0 = hold::Hold::new(l0, value::Value::from(1));
    let spec_prob = solve::LevelSpec::from_request(
        &solve::SolveRequest::new(Arc::clone(&prob), level::Id::new(1))
            .with_held(vec![impossible_l0]),
        Arc::new(cfg),
        exec::Execution::Inline,
        exec::SolveId::new(2),
    );
    let res_prob = solve::EpochCoordinator::new()
        .solve_level(spec_prob, solve::LevelRuntime::new(None))
        .unwrap();
    assert_eq!(res_prob.verdict, solve::LevelVerdict::Infeasible);
}

#[test]
fn cross_level_basis_adaptation_preserves_basic_slacks_and_warm_starts() {
    // Part 1: NodeLp cross-level basis adaptation with source cuts present.
    let mut b1 = builder::Builder::new();
    let x1 = b1
        .column_domain(
            domain::Bounds::new(0, 10).unwrap(),
            column::Integrality::Continuous,
        )
        .unwrap();
    let y1 = b1
        .column_domain(
            domain::Bounds::new(0, 10).unwrap(),
            column::Integrality::Continuous,
        )
        .unwrap();
    b1.add_row(row::Row::at_most(
        vec![(x1, 1), (y1, 1)],
        10,
        model_origin(0),
    ))
    .unwrap();
    let o1 = b1.objective(vec![(x1, -1), (y1, -3)]).unwrap();
    b1.level(level::Level::new(
        o1,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let prob1 = Arc::new(b1.build());

    let mut lp1 =
        lp_node::NodeLp::new(Arc::clone(&prob1), lp_solver::LpOptions::default()).unwrap();
    let cut1 = row_origin::RowRef::Pool(row_origin::PoolRef::new(0));
    assert!(matches!(
        lp1.append_cut(&[(x1, 1), (y1, 2)], 8, prob1.validity(), cut1)
            .unwrap(),
        lp_node::CutAppended::Applied(_)
    ));

    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let out1 = lp1
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    assert!(matches!(
        out1,
        lp_node::NodeOutcome::Optimal {
            safe_bound: Some(ref bound),
            ..
        } if *bound == number::Rational::from(-12)
    ));
    assert_ne!(
        lp1.iterate().unwrap().cut_status(cut1),
        Some(basis::VarBasisStatus::Basic)
    );
    let snap = lp1.save_basis(basis::WeightRetention::Keep);

    // Target problem mirrors a subsequent lexicographic level where a new held row `r_held` was
    // appended at the end of the base matrix (`nrows = 2`).
    let mut b2 = builder::Builder::new();
    let x2 = b2
        .column_domain(
            domain::Bounds::new(0, 10).unwrap(),
            column::Integrality::Continuous,
        )
        .unwrap();
    let y2 = b2
        .column_domain(
            domain::Bounds::new(0, 10).unwrap(),
            column::Integrality::Continuous,
        )
        .unwrap();
    b2.add_row(row::Row::at_most(
        vec![(x2, 1), (y2, 1)],
        10,
        model_origin(0),
    ))
    .unwrap();
    let r_held = b2
        .add_row(row::Row::at_most(
            vec![(x2, -1), (y2, 1)],
            2,
            model_origin(1),
        ))
        .unwrap();
    let o2 = b2.objective(vec![(x2, -1), (y2, -3)]).unwrap();
    b2.level(level::Level::new(
        o2,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let prob2 = Arc::new(b2.build());

    let mut lp2 =
        lp_node::NodeLp::new(Arc::clone(&prob2), lp_solver::LpOptions::default()).unwrap();
    assert_eq!(
        lp2.load_basis(&snap),
        Err(lp_node::NodeError::Basis(basis::BasisError::Foreign))
    );
    lp2.load_basis_or_adapt(&snap).unwrap();

    // Newly appended base row must start with a `Basic` slack (never inheriting `cut1`'s non-basic
    // slot status).
    let adapted_snap = lp2.save_basis(basis::WeightRetention::Discard);
    assert_eq!(
        lp2.basis_row_status(&adapted_snap, r_held),
        Some(basis::VarBasisStatus::Basic)
    );

    let out2 = lp2
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    assert!(matches!(
        out2,
        lp_node::NodeOutcome::Optimal {
            safe_bound: Some(ref bound),
            ..
        } if *bound == number::Rational::from(-22)
    ));

    // Part 2: Direct LpSolver cross-level basis adaptation.
    let mut sb1 = lp_solver::LpBuilder::new();
    let svx1 = sb1
        .add_var(domain::Endpoint::Finite(0), domain::Endpoint::Finite(10))
        .unwrap();
    let svy1 = sb1
        .add_var(domain::Endpoint::Finite(0), domain::Endpoint::Finite(10))
        .unwrap();
    sb1.add_row(vec![(svx1, 1), (svy1, 1)], domain::Range::AtMost(10))
        .unwrap();
    sb1.set_objective(raw::RawSense::Minimize, vec![(svx1, -1), (svy1, -3)])
        .unwrap();
    let mut slp1 = sb1
        .build_with_options(lp_solver::LpOptions::default())
        .unwrap();
    let _ = slp1.solve().unwrap();
    let ssnap1 = slp1.basis_snapshot(basis::WeightRetention::Keep);

    let mut sb2 = lp_solver::LpBuilder::new();
    let svx2 = sb2
        .add_var(domain::Endpoint::Finite(0), domain::Endpoint::Finite(10))
        .unwrap();
    let svy2 = sb2
        .add_var(domain::Endpoint::Finite(0), domain::Endpoint::Finite(10))
        .unwrap();
    sb2.add_row(vec![(svx2, 1), (svy2, 1)], domain::Range::AtMost(10))
        .unwrap();
    let sr_held = sb2
        .add_row(vec![(svx2, -1), (svy2, 1)], domain::Range::AtMost(2))
        .unwrap();
    sb2.set_objective(raw::RawSense::Minimize, vec![(svx2, -1), (svy2, -3)])
        .unwrap();
    let mut slp2 = sb2
        .build_with_options(lp_solver::LpOptions::default())
        .unwrap();
    assert_eq!(
        slp2.load_basis(&ssnap1),
        Err(lp_solver::LpError::Basis(basis::BasisError::Foreign))
    );
    slp2.load_basis_or_adapt(&ssnap1).unwrap();
    let ssnap2 = slp2.basis_snapshot(basis::WeightRetention::Discard);
    assert_eq!(
        slp2.basis_row_status(&ssnap2, sr_held),
        Some(basis::VarBasisStatus::Basic)
    );
    let sout2 = slp2.solve().unwrap();
    assert_eq!(sout2.verdict(), lp_solver::LpVerdict::Optimal);
    assert_eq!(sout2.objective(), Some(&number::Rational::from(-22)));
}

#[derive(Default)]
struct RecordingObserver {
    events: Vec<solve::ProgressEvent>,
}

impl solve::ProgressObserver for RecordingObserver {
    fn on_event(&mut self, event: &solve::ProgressEvent) {
        self.events.push(event.clone());
    }
}

#[test]
fn pure_lp_rejects_tie_entries_while_lex_resolves_ties() {
    let mut b = builder::Builder::new();
    let x0 = b
        .add_column(column::Column::bounded(0, 2, column::Integrality::Continuous).unwrap())
        .unwrap();
    let x1 = b
        .add_column(column::Column::bounded(0, 2, column::Integrality::Continuous).unwrap())
        .unwrap();
    let z0 = b
        .add_column(column::Column::fixed(1, column::Integrality::Integer).unwrap())
        .unwrap();
    b.row(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        model_origin(0),
    )
    .unwrap();
    let o0 = b.objective(vec![(x0, 1), (x1, 1)]).unwrap();
    let o1 = b.objective(vec![(x0, 1)]).unwrap();
    b.level(level::Level::new(
        o0,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    b.level(level::Level::new(
        o1,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    b.tie(tie::Entry::new(tie::Coordinate::new(0), z0, 1))
        .unwrap();
    let prob = Arc::new(b.build());

    let cfg = config::EngineConfig::default();
    assert!(
        !pure_lp::is_pure_lp(&prob, &cfg),
        "direct pure_lp dispatch must reject problems with tie entries"
    );

    let out = solve::LexOrchestrator::new()
        .solve(prob, &cfg, &solve::SolveOptions::new())
        .unwrap();
    assert_eq!(out.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(
        out.levels.level_values,
        vec![number::Rational::from(1), number::Rational::from(0)]
    );
}

fn build_mixed_tolerance_mip() -> Arc<problem::MipProblem> {
    let mut b = builder::Builder::new();
    let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x2 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let u = b
        .column_domain(
            domain::Bounds::new(0, 5).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
    let c = b
        .column_domain(
            domain::Bounds::new(0, 10).unwrap(),
            column::Integrality::Continuous,
        )
        .unwrap();

    b.add_row(row::Row::at_least(
        vec![(x0, 2), (x1, 3), (x2, 4), (u, 1)],
        5,
        model_origin(0),
    ))
    .unwrap();
    b.add_row(row::Row::at_least(
        vec![(u, 2), (c, 2), (x0, 1)],
        7,
        model_origin(1),
    ))
    .unwrap();
    b.add_row(row::Row::at_most(
        vec![(x1, 1), (x2, 1), (u, 1)],
        4,
        model_origin(2),
    ))
    .unwrap();

    let o0 = b
        .objective(vec![(x0, 3), (x1, 2), (x2, 5), (u, 2), (c, 1)])
        .unwrap();
    let o1 = b
        .objective(vec![(x0, -2), (x1, 4), (u, -1), (c, 2)])
        .unwrap();
    let o2 = b.objective(vec![(x2, -3), (x1, -1), (c, 1)]).unwrap();

    b.level(level::Level::new(
        o0,
        0,
        None,
        level::Rule::Absolute { amount: 2 },
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    b.level(level::Level::new(
        o1,
        0,
        None,
        level::Rule::Tolerance {
            numerator: 1,
            denominator: 4,
        },
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    b.level(level::Level::new(
        o2,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    b.tie(tie::Entry::new(tie::Coordinate::new(0), x0, 1))
        .unwrap();
    b.tie(tie::Entry::new(tie::Coordinate::new(1), u, -1))
        .unwrap();
    Arc::new(b.build())
}

#[test]
fn tolerance_hold_incumbent_carryover_observer_and_oracle_agreement() {
    let prob = build_mixed_tolerance_mip();
    let bare_cfg = bare_reference_config();
    let default_cfg = config::EngineConfig::new();
    let mut par4_cfg = config::EngineConfig::new();
    par4_cfg.runtime.execution =
        types::ExecutionMode::Dedicated(types::WorkerCount::new(4).unwrap());

    let mut obs = RecordingObserver::default();
    let bare_out = solve::LexOrchestrator::new()
        .solve(Arc::clone(&prob), &bare_cfg, &solve::SolveOptions::new())
        .unwrap();
    let def_out = solve::LexOrchestrator::new()
        .solve_with_observer(
            Arc::clone(&prob),
            &default_cfg,
            &solve::SolveOptions::new(),
            Some(&mut obs),
        )
        .unwrap();
    let par4_out = solve::LexOrchestrator::new()
        .solve(Arc::clone(&prob), &par4_cfg, &solve::SolveOptions::new())
        .unwrap();

    assert_eq!(bare_out.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(def_out.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(par4_out.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(def_out.levels.level_values, bare_out.levels.level_values);
    assert_eq!(par4_out.levels.level_values, bare_out.levels.level_values);

    // Observer must receive level transitions across all 3 levels with monotonically non-decreasing
    // cumulative work_units (`prior_work`).
    let finished_levels: Vec<level::Id> = obs
        .events
        .iter()
        .filter_map(|ev| match ev {
            solve::ProgressEvent::LevelFinished { level, .. } => Some(*level),
            _ => None,
        })
        .collect();
    assert_eq!(
        finished_levels,
        vec![level::Id::new(0), level::Id::new(1), level::Id::new(2)]
    );

    let mut last_work = 0_u64;
    for ev in &obs.events {
        let w = match ev {
            solve::ProgressEvent::Incumbent { work_units, .. }
            | solve::ProgressEvent::Bound { work_units, .. }
            | solve::ProgressEvent::LevelFinished { work_units, .. } => *work_units,
            _ => continue,
        };
        assert!(
            w >= last_work,
            "cumulative work_units regressed across level boundary: {w} < {last_work}"
        );
        last_work = w;
    }

    // Strict prefix determinism check: solving with large global budget gives byte-for-byte
    // identical event trace and outcomes, and solving with partial budget matches a prefix of the
    // unlimited run.
    let mut cfg_limited = default_cfg;
    let total_raw = def_out.metrics.total_raw();
    cfg_limited.control.work.work_limit = Some(total_raw + 10_000);
    let mut obs_limited = RecordingObserver::default();
    let out_limited = solve::LexOrchestrator::new()
        .solve_with_observer(
            Arc::clone(&prob),
            &cfg_limited,
            &solve::SolveOptions::new(),
            Some(&mut obs_limited),
        )
        .unwrap();
    assert_eq!(out_limited.levels.level_values, def_out.levels.level_values);
    assert_eq!(obs_limited.events, obs.events);

    if total_raw > 200 {
        let mut cfg_half = default_cfg;
        cfg_half.control.work.work_limit = Some(total_raw / 2);
        let mut obs_half = RecordingObserver::default();
        let out_half = solve::LexOrchestrator::new()
            .solve_with_observer(
                Arc::clone(&prob),
                &cfg_half,
                &solve::SolveOptions::new(),
                Some(&mut obs_half),
            )
            .unwrap();
        let mut cfg_half2 = cfg_half;
        cfg_half2.control.work.work_limit = Some(total_raw / 2);
        let mut obs_half2 = RecordingObserver::default();
        let out_half2 = solve::LexOrchestrator::new()
            .solve_with_observer(
                Arc::clone(&prob),
                &cfg_half2,
                &solve::SolveOptions::new(),
                Some(&mut obs_half2),
            )
            .unwrap();
        assert_eq!(out_half.status.verdict, out_half2.status.verdict);
        assert_eq!(out_half.levels.level_values, out_half2.levels.level_values);
        assert_eq!(out_half.metrics.total_raw(), out_half2.metrics.total_raw());
        assert_eq!(obs_half.events, obs_half2.events);
        let half_limit = total_raw / 2;
        let cmp_len = obs_half
            .events
            .iter()
            .rposition(|ev| match ev {
                solve::ProgressEvent::Bound { work_units, .. }
                | solve::ProgressEvent::Incumbent { work_units, .. } => *work_units < half_limit,
                solve::ProgressEvent::LevelStarted { .. }
                | solve::ProgressEvent::LevelFinished { .. }
                | _ => false,
            })
            .map_or(0, |idx| idx + 1);
        assert!(cmp_len > 0);
        assert_eq!(obs_half.events.get(..cmp_len), obs.events.get(..cmp_len));
    }

    // Multi-component Combination::Max with mixed Taking / Idle participation.
    let c_prob1 = build_mixed_tolerance_mip();
    let c_prob2 = build_mixed_tolerance_mip();
    let comps = vec![
        holds::ComponentInput::new(c_prob1).with_participation(holds::Participation::Taking),
        holds::ComponentInput::new(c_prob2).with_participation(holds::Participation::Idle),
    ];
    let mut max_opts = solve::SolveOptions::new();
    let mut combos = BTreeMap::new();
    combos.insert(level::Id::new(0), holds::Combination::Max);
    max_opts.level_combinations = combos;

    let max_bare = solve::LexOrchestrator::new()
        .solve_components(&comps, &bare_cfg, &max_opts)
        .unwrap();
    let max_def = solve::LexOrchestrator::new()
        .solve_components(&comps, &default_cfg, &max_opts)
        .unwrap();
    assert_eq!(max_bare.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(max_def.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(max_def.levels.level_values, max_bare.levels.level_values);
}
