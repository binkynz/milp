#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use milp_core::model::{builder, column, level, problem, row};
use milp_core::{check, clock, domain};
use milp_exact::number;
use milp_mip::config;
use milp_mip::config::types;
use milp_mip::{metrics, solve};

fn build_branching_multiknap(n: usize, num_knaps: usize) -> Arc<problem::MipProblem> {
    let mut mb = builder::Builder::new();
    let mut cols = Vec::with_capacity(n);
    for _ in 0..n {
        cols.push(
            mb.column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap(),
        );
    }

    // Disjoint 6-variable covering blocks ensure all-zeros is infeasible and pre-LP must work.
    let mut tag = 0_u32;
    for chunk in cols.chunks_exact(6) {
        let terms: Vec<(column::Id, i64)> = chunk.iter().map(|&c| (c, 1)).collect();
        mb.row_domain(
            terms,
            domain::Range::AtLeast(1),
            row::Origin::Model(row::Tag::new(tag)),
        )
        .unwrap();
        tag += 1;
    }

    // Sparse coupled multidimensional knapsack rows with heterogeneous weights and fractional RHS
    // so root LP solves quickly (<= 40k work) while the integrality gap requires branching.
    for r in 0..num_knaps {
        let mut terms = Vec::new();
        let mut total_w = 0_i64;
        for (i, &c) in cols.iter().enumerate() {
            if (i + r * 3) % 5 < 3 {
                let w = 7_i64 + i64::try_from((i * (r + 3) + r * 5) % 13).unwrap();
                terms.push((c, w));
                total_w += w;
            }
        }
        let rhs = (total_w * 37) / 100 + 1;
        mb.row_domain(
            terms,
            domain::Range::AtMost(rhs),
            row::Origin::Model(row::Tag::new(tag)),
        )
        .unwrap();
        tag += 1;
    }

    let obj_terms: Vec<(column::Id, i64)> = cols
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let cost = -(10_i64 + i64::try_from((i * 11 + 3) % 19).unwrap());
            (c, cost)
        })
        .collect();
    let obj = mb.objective(obj_terms).unwrap();
    mb.level(level::Level::new(
        obj,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    Arc::new(mb.build())
}

fn build_multilevel_branching_problem() -> Arc<problem::MipProblem> {
    // 144-variable 3-level binary model:
    // - Level 0 minimizes fixed sum over 36 4-var covering blocks with a mild non-TU parity cap,
    //   settling cleanly within < 120k work.
    // - Level 1 minimizes secondary routing costs across the tied optimal face.
    // - Level 2 breaks ties via a weighted balance objective.
    let n = 144_usize;
    let mut mb = builder::Builder::new();
    let mut cols = Vec::with_capacity(n);
    for _ in 0..n {
        cols.push(
            mb.column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap(),
        );
    }

    let mut tag = 0_u32;
    for chunk in cols.chunks_exact(4) {
        let terms: Vec<(column::Id, i64)> = chunk.iter().map(|&c| (c, 1)).collect();
        mb.row_domain(
            terms,
            domain::Range::AtLeast(1),
            row::Origin::Model(row::Tag::new(tag)),
        )
        .unwrap();
        tag += 1;
    }

    let mut odd_cap_terms = Vec::with_capacity(n);
    let mut o0_terms = Vec::with_capacity(n);
    let mut o1_terms = Vec::with_capacity(n);
    let mut o2_terms = Vec::with_capacity(n);
    for (i, &c) in cols.iter().enumerate() {
        odd_cap_terms.push((c, 2_i64));
        o0_terms.push((c, 1_i64 + i64::try_from(i % 2).unwrap()));
        o1_terms.push((c, 3_i64 + i64::try_from((i * 5) % 11).unwrap()));
        o2_terms.push((c, 2_i64 + i64::try_from((i * 7) % 13).unwrap()));
    }
    mb.row_domain(
        odd_cap_terms,
        domain::Range::AtMost(85),
        row::Origin::Model(row::Tag::new(tag)),
    )
    .unwrap();

    let o0 = mb.objective(o0_terms).unwrap();
    let o1 = mb.objective(o1_terms).unwrap();
    let o2 = mb.objective(o2_terms).unwrap();
    mb.level(level::Level::new(
        o0,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    mb.level(level::Level::new(
        o1,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    mb.level(level::Level::new(
        o2,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    Arc::new(mb.build())
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MetricsSignature {
    total_raw: u64,
    total_ticks: u64,
    node_lp_raw: u64,
    heur_lp_raw: u64,
    nodes_processed: u64,
    nodes_pruned: u64,
    nodes_branched: u64,
    strong_probes: u64,
    cuts_generated: u64,
    cuts_applied: u64,
    conflicts_learned: u64,
    incumbents_found: u64,
    epochs: u64,
    stall_epochs: u64,
    lp_pressure_ppm: u64,
    avg_fractionality_ppm: u64,
    phase_raw: Vec<u64>,
    root_dual: Option<number::Rational>,
    dual: Option<number::Rational>,
    incumbent: Option<number::Rational>,
    family_counts: Vec<u64>,
}

fn metrics_signature(m: &metrics::SearchMetrics) -> MetricsSignature {
    let phase_raw = metrics::Phase::ALL
        .iter()
        .map(|&p| m.phase_raw(p))
        .collect();
    let stats = m.global_clock().stats();
    let family_counts = clock::CounterFamily::ALL
        .iter()
        .map(|&f| stats.get(f))
        .collect();

    MetricsSignature {
        total_raw: m.total_raw(),
        total_ticks: m.total_ticks().get(),
        node_lp_raw: m.node_lp_raw(),
        heur_lp_raw: m.heur_lp_raw(),
        nodes_processed: m.nodes_processed(),
        nodes_pruned: m.nodes_pruned(),
        nodes_branched: m.nodes_branched(),
        strong_probes: m.strong_probes(),
        cuts_generated: m.cuts_generated(),
        cuts_applied: m.cuts_applied(),
        conflicts_learned: m.conflicts_learned(),
        incumbents_found: m.incumbents_found(),
        epochs: m.epochs(),
        stall_epochs: m.stall_epochs(),
        lp_pressure_ppm: m.lp_pressure_ppm(),
        avg_fractionality_ppm: m.avg_fractionality_ppm(),
        phase_raw,
        root_dual: m.root_dual_bound().cloned(),
        dual: m.dual_bound().cloned(),
        incumbent: m.incumbent_bound().cloned(),
        family_counts,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OutcomeSignature {
    verdict: solve::LevelVerdict,
    stop_reason: solve::StopReason,
    level_values: Vec<number::Rational>,
    dual_bounds: Vec<Option<number::Rational>>,
    metrics: MetricsSignature,
    records: Vec<(
        solve::LevelRecordStatus,
        solve::LevelRecordBounds,
        MetricsSignature,
    )>,
}

fn outcome_signature(out: &solve::SolveOutcome) -> OutcomeSignature {
    OutcomeSignature {
        verdict: out.status.verdict,
        stop_reason: out.status.stop_reason,
        level_values: out.levels.level_values.clone(),
        dual_bounds: out.levels.dual_bounds.clone(),
        metrics: metrics_signature(&out.metrics),
        records: out
            .levels
            .records
            .iter()
            .map(|r| (r.status, r.bounds.clone(), metrics_signature(&r.metrics)))
            .collect(),
    }
}

#[test]
fn non_starvation_keeps_root_heuristics_proportional_and_reaches_branching_nodes() {
    let medium = build_branching_multiknap(600, 4);
    let large = build_branching_multiknap(1_400, 4);

    for (label, prob) in [("medium_600", &medium), ("large_1400", &large)] {
        let mut checked_cases = 0_usize;
        for workers in [1_u16, 4_u16] {
            for limit in [250_000_u64, 500_000_u64] {
                let mut cfg = config::EngineConfig::default().with_work_limit(Some(limit));
                if workers > 1 {
                    cfg = cfg.with_execution(types::ExecutionMode::Dedicated(
                        types::WorkerCount::new(workers).unwrap(),
                    ));
                    cfg.control.work.slice.epoch_slice = types::PositiveWork::new(64).unwrap();
                    cfg.control.work.parallel_threshold = types::ParallelThreshold::AlwaysParallel;
                }

                let out = solve::solve(Arc::clone(prob), &cfg).unwrap();
                if let Some(inc) = out.witnesses.incumbent.as_ref() {
                    assert!(
                        check::check_problem(
                            prob,
                            &inc.candidate.values,
                            check::CheckMode::Integral,
                        )
                        .is_ok(),
                        "{label} w={workers} limit={limit}: incumbent failed exact check"
                    );
                }
                if out.status.verdict != solve::LevelVerdict::Optimal
                    && out.metrics.phase_raw(metrics::Phase::RootLp) <= 40_000
                {
                    checked_cases += 1;
                    let root_heur = out.metrics.phase_raw(metrics::Phase::RootHeuristics);
                    assert!(
                        root_heur < 180_000,
                        "{label} w={workers} limit={limit}: RootHeuristics={root_heur} >= 180_000 (root_lp={}, node_lp={})",
                        out.metrics.phase_raw(metrics::Phase::RootLp),
                        out.metrics.node_lp_raw()
                    );
                    assert!(
                        out.metrics.nodes_processed() >= 1,
                        "{label} w={workers} limit={limit}: starved B&B with nodes_processed=0 (root_heur={root_heur}, root_lp={}, node_lp={})",
                        out.metrics.phase_raw(metrics::Phase::RootLp),
                        out.metrics.node_lp_raw()
                    );
                }
            }
        }
        assert!(
            checked_cases >= 2,
            "{label}: expected at least 2 non-optimal low-LP cases, got {checked_cases}"
        );
    }
}

#[test]
fn strict_prefix_determinism_across_work_limits_and_worker_counts() {
    let prob = build_multilevel_branching_problem();

    for workers in [1_u16, 4_u16] {
        let make_cfg = |limit: Option<u64>| {
            let mut cfg = config::EngineConfig::default().with_work_limit(limit);
            if workers > 1 {
                cfg = cfg.with_execution(types::ExecutionMode::Dedicated(
                    types::WorkerCount::new(workers).unwrap(),
                ));
                cfg.control.work.slice.epoch_slice = types::PositiveWork::new(64).unwrap();
                cfg.control.work.parallel_threshold = types::ParallelThreshold::AlwaysParallel;
            }
            cfg
        };

        let r150_a = solve::solve(Arc::clone(&prob), &make_cfg(Some(150_000))).unwrap();
        let r150_b = solve::solve(Arc::clone(&prob), &make_cfg(Some(150_000))).unwrap();
        let r300_a = solve::solve(Arc::clone(&prob), &make_cfg(Some(300_000))).unwrap();
        let r300_b = solve::solve(Arc::clone(&prob), &make_cfg(Some(300_000))).unwrap();
        let runl_a = solve::solve(Arc::clone(&prob), &make_cfg(None)).unwrap();
        let runl_b = solve::solve(Arc::clone(&prob), &make_cfg(None)).unwrap();

        let s150_a = outcome_signature(&r150_a);
        let s150_b = outcome_signature(&r150_b);
        let s300_a = outcome_signature(&r300_a);
        let s300_b = outcome_signature(&r300_b);
        let sunl_a = outcome_signature(&runl_a);
        let sunl_b = outcome_signature(&runl_b);

        assert_eq!(s150_a, s150_b, "repeatability failed at 150k w={workers}");
        assert_eq!(s300_a, s300_b, "repeatability failed at 300k w={workers}");
        assert_eq!(sunl_a, sunl_b, "repeatability failed at None w={workers}");

        assert_eq!(runl_a.status.verdict, solve::LevelVerdict::Optimal);
        assert_eq!(runl_a.levels.records.len(), 3);

        let completed_150 = r150_a
            .levels
            .records
            .iter()
            .take_while(|rec| {
                rec.status.verdict == solve::LevelVerdict::Optimal
                    && rec.status.stop_reason == solve::StopReason::Completed
            })
            .count();
        let completed_300 = r300_a
            .levels
            .records
            .iter()
            .take_while(|rec| {
                rec.status.verdict == solve::LevelVerdict::Optimal
                    && rec.status.stop_reason == solve::StopReason::Completed
            })
            .count();
        assert!(
            completed_150 >= 1,
            "expected >= 1 completed prefix level under 150k at w={workers}, got {completed_150}"
        );
        assert!(completed_300 >= completed_150);

        for k in 0..completed_150 {
            let rec_150 = s150_a.records.get(k).unwrap();
            let rec_300 = s300_a.records.get(k).unwrap();
            let rec_unl = sunl_a.records.get(k).unwrap();
            assert_eq!(
                rec_150, rec_300,
                "prefix level {k} diverged between 150k and 300k at w={workers}"
            );
            assert_eq!(
                rec_150, rec_unl,
                "prefix level {k} diverged between 150k and None at w={workers}"
            );
        }
        for k in 0..completed_300 {
            let rec_300 = s300_a.records.get(k).unwrap();
            let rec_unl = sunl_a.records.get(k).unwrap();
            assert_eq!(
                rec_300, rec_unl,
                "prefix level {k} diverged between 300k and None at w={workers}"
            );
        }
    }
}
