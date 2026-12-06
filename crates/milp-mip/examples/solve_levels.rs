//! End-to-end demonstration of single-worker inline solving, multi-worker shared
//! `ThreadPool` solving, lexicographic multi-objective solving, and (with `--features vipr`)
//! parallel certified VIPR 1.0 proof emission via `milp_mip`.

use std::error::Error;
use std::sync::Arc;

use milp_core::model::{builder, column, level, problem, row};
use milp_core::{domain, exec};
use milp_mip::config::types;
use milp_mip::{config, solve};

fn build_single_level_knapsack() -> Result<Arc<problem::MipProblem>, Box<dyn Error>> {
    let mut mb = builder::Builder::new();
    let weights = [3_i64, 4, 2, 5, 3, 6, 4, 2];
    let profits = [-7_i64, -9, -4, -10, -6, -11, -8, -5];
    let mut vars = Vec::with_capacity(weights.len());
    for _ in weights {
        vars.push(mb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?);
    }

    let cap_terms: Vec<(column::Id, i64)> = vars.iter().copied().zip(weights).collect();
    mb.row_domain(
        cap_terms,
        domain::Range::AtMost(13),
        row::Origin::Model(row::Tag::new(0)),
    )?;
    for (idx, chunk) in vars.chunks_exact(2).enumerate() {
        let pair = chunk.to_vec();
        if let [a, b] = pair.as_slice() {
            let tag = u32::try_from(idx + 1)?;
            mb.row_domain(
                vec![(*a, 1), (*b, 1)],
                domain::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(tag)),
            )?;
        }
    }

    let obj_terms: Vec<(column::Id, i64)> = vars.into_iter().zip(profits).collect();
    let obj = mb.objective(obj_terms)?;
    mb.level(level::Level::new(
        obj,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))?;

    Ok(Arc::new(mb.build()))
}

fn build_two_level_allocation() -> Result<Arc<problem::MipProblem>, Box<dyn Error>> {
    let mut mb = builder::Builder::new();
    let x0 = mb.column_domain(domain::Bounds::new(0, 4)?, column::Integrality::Integer)?;
    let x1 = mb.column_domain(domain::Bounds::new(0, 4)?, column::Integrality::Integer)?;
    let x2 = mb.column_domain(domain::Bounds::new(0, 4)?, column::Integrality::Integer)?;

    mb.row_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::AtLeast(5),
        row::Origin::Model(row::Tag::new(0)),
    )?;
    mb.row_domain(
        vec![(x0, 2), (x1, 1)],
        domain::Range::AtLeast(3),
        row::Origin::Model(row::Tag::new(1)),
    )?;

    let obj0 = mb.objective(vec![(x0, 1), (x1, 1), (x2, 1)])?;
    let obj1 = mb.objective(vec![(x0, 3), (x1, 1), (x2, 2)])?;
    mb.level(level::Level::new(
        obj0,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))?;
    mb.level(level::Level::new(
        obj1,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))?;

    Ok(Arc::new(mb.build()))
}

fn main() -> Result<(), Box<dyn Error>> {
    let knapsack = build_single_level_knapsack()?;

    // 1. Single-thread solve using default configuration.
    let single_cfg = config::EngineConfig::default();
    let single_out = solve::solve(Arc::clone(&knapsack), &single_cfg)?;
    println!(
        "single-thread: verdict={:?} obj={:?} nodes={}",
        single_out.verdict(),
        single_out.levels.level_values,
        single_out.metrics.nodes_processed()
    );

    // 2. Deterministic multi-worker solve on a caller-owned ThreadPool.
    let workers = exec::WorkerCount::new(4)?;
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers))?;
    let pool_exec = exec::Execution::Pool { pool, workers };
    let pool_out = solve::solve_with(Arc::clone(&knapsack), &single_cfg, pool_exec.clone(), None)?;
    println!(
        "pool-4-worker: verdict={:?} obj={:?} work={}",
        pool_out.verdict(),
        pool_out.levels.level_values,
        pool_out.metrics.total_ticks().get()
    );

    // 3. Multi-level lexicographic solve via LexOrchestrator.
    let lex_problem = build_two_level_allocation()?;
    let lex_out = solve::LexOrchestrator::new().solve(
        lex_problem,
        &single_cfg,
        &solve::SolveOptions::new(),
    )?;
    println!(
        "lexicographic: verdict={:?} levels={:?}",
        lex_out.verdict(),
        lex_out.levels.level_values
    );

    // 4. Parallel certified VIPR 1.0 proof emission (enabled with `--features vipr`).
    #[cfg(feature = "vipr")]
    {
        let cert_cfg = config::EngineConfig::certified()
            .with_execution(types::ExecutionMode::Dedicated(types::WorkerCount::new(4)?));
        let cert_out = solve::solve_with(knapsack, &cert_cfg, pool_exec, None)?;
        if let Some(bytes) = cert_out.witnesses.vipr_proof.as_deref() {
            println!(
                "certified-vipr-4-worker: verdict={:?} obj={:?} vipr_bytes={}",
                cert_out.verdict(),
                cert_out.levels.level_values,
                bytes.len()
            );
        }
    }
    #[cfg(not(feature = "vipr"))]
    {
        let _ = (knapsack, pool_exec, types::FeatureSwitch::On);
    }

    Ok(())
}
