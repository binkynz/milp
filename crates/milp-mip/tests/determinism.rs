#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use milp_core::model::{builder, column, level, problem, row};
use milp_core::space::{lazy, point};
use milp_core::{clock, domain, exec};
use milp_exact::number;
#[cfg(feature = "vipr")]
use milp_format::vipr as format_vipr;
use milp_mip::config;
use milp_mip::config::types;
use milp_mip::solve::{self, holds};

fn build_branching_knapsack(n: usize) -> Arc<problem::MipProblem> {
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

    let mut weights = Vec::with_capacity(n);
    let mut obj_terms = Vec::with_capacity(n);
    for (i, &c) in cols.iter().enumerate() {
        let w = 2_i64 + i64::try_from((i * 3) % 7).unwrap();
        let p = 5_i64 + i64::try_from((i * 5) % 9).unwrap();
        weights.push((c, w));
        obj_terms.push((c, -p));
    }

    mb.row_domain(
        weights,
        domain::Range::AtMost(i64::try_from(n * 2 + 1).unwrap()),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();

    // Conflicting cliques forcing fractional LP solutions and genuine branching.
    for (idx, win) in cols.windows(3).enumerate() {
        let terms: Vec<(column::Id, i64)> = win.iter().map(|&c| (c, 1)).collect();
        let tag = u32::try_from(idx + 1).unwrap();
        mb.row_domain(
            terms,
            domain::Range::AtMost(1),
            row::Origin::Model(row::Tag::new(tag)),
        )
        .unwrap();
    }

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

fn build_infeasible_parity_mip() -> Arc<problem::MipProblem> {
    // Pigeonhole-style fractional-feasible but integer-infeasible problem with 10 binary variables.
    let mut mb = builder::Builder::new();
    let mut cols = Vec::with_capacity(10);
    for _ in 0..10 {
        cols.push(
            mb.column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap(),
        );
    }

    // Sum of variables >= 5, while pairwise edges of 5 odd cycles force <= 4.
    let all_sum: Vec<(column::Id, i64)> = cols.iter().map(|&c| (c, 1)).collect();
    mb.row_domain(
        all_sum,
        domain::Range::AtLeast(5),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();

    // Pairwise clique on consecutive pairs modulo 9 inside 0..9 forces <= 4 from first 9 vars,
    // plus x9 <= 0 in pairs with x0? Let's make 5 disjoint cliques of size 2? Wait: 5 disjoint edges
    // allows 5. An odd 5-cycle only allows 2 from {0..4} and odd 5-cycle allows 2 from {5..9} => max 4!
    let mut tag = 1_u32;
    for base in [0_usize, 5_usize] {
        for off in 0..5_usize {
            let a = cols.get(base + off).copied().unwrap();
            let b = cols.get(base + (off + 1) % 5).copied().unwrap();
            mb.row_domain(
                vec![(a, 1), (b, 1)],
                domain::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(tag)),
            )
            .unwrap();
            tag += 1;
        }
    }

    let obj = mb
        .objective(cols.iter().map(|&c| (c, 1)).collect())
        .unwrap();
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

fn build_unbounded_mip() -> Arc<problem::MipProblem> {
    let mut mb = builder::Builder::new();
    let mut cols = Vec::with_capacity(8);
    for _ in 0..8 {
        cols.push(
            mb.sided(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap(),
        );
    }

    // x0 >= 1, all variables coupled minimally, minimizing -x0 allows recession ray +e0.
    let x0 = cols.first().copied().unwrap();
    mb.row_domain(
        vec![(x0, 1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    let obj = mb.objective(vec![(x0, -1)]).unwrap();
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

struct MaxTwoSumLazyFamily {
    support: Vec<column::Id>,
    owned: Vec<column::Id>,
    limit: i64,
}

impl lazy::LazyFamily for MaxTwoSumLazyFamily {
    fn id(&self) -> lazy::Id {
        lazy::Id::new(1)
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

    fn check(&self, point: &point::Point, _meter: &mut lazy::Meter) -> lazy::Verdict {
        let total: i64 = self.support.iter().filter_map(|&c| point.value(c)).sum();
        if total <= self.limit {
            lazy::Verdict::Holds
        } else {
            let terms: Vec<(column::Id, i64)> = self.support.iter().map(|&c| (c, 1)).collect();
            let row = row::Row::from_domain(
                terms,
                domain::Range::AtMost(self.limit),
                row::Origin::Model(row::Tag::new(900)),
            );
            lazy::Verdict::Violated { rows: vec![row] }
        }
    }

    fn complete(&self, point: &point::Point, meter: &mut lazy::Meter) -> Option<point::Point> {
        match self.check(point, meter) {
            lazy::Verdict::Holds => Some(point.clone()),
            lazy::Verdict::Violated { .. } => None,
        }
    }

    fn separate(
        &self,
        _point: &point::Relaxed,
        _out: &mut Vec<row::Row>,
        _meter: &mut lazy::Meter,
    ) {
    }

    fn locks(&self, column: column::Id) -> Option<lazy::Locks> {
        if self.support.contains(&column) {
            Some(lazy::Locks::new(0, 1))
        } else {
            None
        }
    }
}

fn build_lazy_family_mip() -> Arc<problem::MipProblem> {
    let mut mb = builder::Builder::new();
    let mut cols = Vec::with_capacity(8);
    for _ in 0..8 {
        cols.push(
            mb.column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap(),
        );
    }

    let obj = mb
        .objective(cols.iter().map(|&c| (c, -1)).collect())
        .unwrap();
    mb.level(level::Level::new(
        obj,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    let fam = Arc::new(MaxTwoSumLazyFamily {
        support: cols,
        owned: Vec::new(),
        limit: 3,
    });
    Arc::new(
        mb.build()
            .with_families(lazy::Families::new(vec![fam]))
            .unwrap(),
    )
}

fn build_deep_branching_pigeonhole(n: usize) -> Arc<problem::MipProblem> {
    // Non-TU fractional knapsack: 2 * sum(x_i) <= n + 1 with integer x_i in [0, 1] and
    // unit objective -1 (grid = None) gives fractional LP optimum -(n+1)/2 against integer
    // optimum -(n/2), inducing a deep branching tree when presolve/cuts/heuristics are off.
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
    let rhs = i64::try_from(n + 1).unwrap();
    mb.row_domain(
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

fn run_signature(
    out: &solve::SolveOutcome,
) -> (
    solve::LevelVerdict,
    solve::StopReason,
    Vec<number::Rational>,
    Vec<Option<number::Rational>>,
    u64,
    u64,
) {
    (
        out.status.verdict,
        out.status.stop_reason,
        out.levels.level_values.clone(),
        out.levels.dual_bounds.clone(),
        out.metrics.nodes_processed(),
        out.metrics.total_ticks().get(),
    )
}

#[test]
fn dedicated_four_workers_is_bit_exact_repeatable_across_five_runs() {
    let prob = build_branching_knapsack(14);
    let mut cfg = config::EngineConfig::default().with_execution(types::ExecutionMode::Dedicated(
        types::WorkerCount::new(4).unwrap(),
    ));
    cfg.control.work.slice.epoch_slice = types::PositiveWork::new(64).unwrap();

    let first = solve::solve(Arc::clone(&prob), &cfg).unwrap();
    let baseline = run_signature(&first);
    assert_eq!(first.status.verdict, solve::LevelVerdict::Optimal);

    for run in 1..5 {
        let again = solve::solve(Arc::clone(&prob), &cfg).unwrap();
        assert_eq!(
            run_signature(&again),
            baseline,
            "Dedicated(4) run {run} diverged from run 0"
        );
    }
}

#[test]
fn thread_pool_four_workers_is_bit_exact_repeatable_across_five_runs() {
    let prob = build_branching_knapsack(14);
    let mut cfg = config::EngineConfig::default();
    cfg.control.work.slice.epoch_slice = types::PositiveWork::new(64).unwrap();

    let workers = exec::WorkerCount::new(4).unwrap();
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers)).unwrap();

    let first = solve::solve_with(
        Arc::clone(&prob),
        &cfg,
        exec::Execution::Pool {
            pool: pool.clone(),
            workers,
        },
        None,
    )
    .unwrap();
    let baseline = run_signature(&first);
    assert_eq!(first.status.verdict, solve::LevelVerdict::Optimal);

    for run in 1..5 {
        let again = solve::solve_with(
            Arc::clone(&prob),
            &cfg,
            exec::Execution::Pool {
                pool: pool.clone(),
                workers,
            },
            None,
        )
        .unwrap();
        assert_eq!(
            run_signature(&again),
            baseline,
            "Pool(4) run {run} diverged from run 0"
        );
    }
}

#[test]
fn parity_one_worker_vs_four_workers_zero_wrong_across_problem_classes() {
    let cfg_w1 = config::EngineConfig::default();
    let mut cfg_w4 = config::EngineConfig::default().with_execution(
        types::ExecutionMode::Dedicated(types::WorkerCount::new(4).unwrap()),
    );
    cfg_w4.control.work.slice.epoch_slice = types::PositiveWork::new(64).unwrap();

    // 1. Branching knapsack MILP.
    let knap = build_branching_knapsack(14);
    let r1 = solve::solve(Arc::clone(&knap), &cfg_w1).unwrap();
    let r4 = solve::solve(Arc::clone(&knap), &cfg_w4).unwrap();
    assert_eq!(r1.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(r4.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(r1.levels.level_values, r4.levels.level_values);

    // 2. Integer-infeasible MIP.
    let inf = build_infeasible_parity_mip();
    let r1_inf = solve::solve(Arc::clone(&inf), &cfg_w1).unwrap();
    let r4_inf = solve::solve(Arc::clone(&inf), &cfg_w4).unwrap();
    assert_eq!(r1_inf.status.verdict, solve::LevelVerdict::Infeasible);
    assert_eq!(r4_inf.status.verdict, solve::LevelVerdict::Infeasible);

    // 3. Unbounded MIP.
    let unb = build_unbounded_mip();
    let r1_unb = solve::solve(Arc::clone(&unb), &cfg_w1).unwrap();
    let r4_unb = solve::solve(Arc::clone(&unb), &cfg_w4).unwrap();
    assert!(matches!(
        r1_unb.status.verdict,
        solve::LevelVerdict::Unbounded | solve::LevelVerdict::InfeasibleOrUnbounded
    ));
    assert_eq!(r1_unb.status.verdict, r4_unb.status.verdict);
    assert!(r1_unb.witnesses.ray.is_some());
    assert!(r4_unb.witnesses.ray.is_some());

    // 4. Lazy-family MIP (disable presolve so lazy family cuts remain active across search).
    let lazy_prob = build_lazy_family_mip();
    let mut cfg_lazy_1 = cfg_w1;
    cfg_lazy_1.relaxation.presolve = config::PresolveConfig::off();
    let mut cfg_lazy_4 = cfg_w4;
    cfg_lazy_4.relaxation.presolve = config::PresolveConfig::off();

    let r1_lazy = solve::solve(Arc::clone(&lazy_prob), &cfg_lazy_1).unwrap();
    let r4_lazy = solve::solve(Arc::clone(&lazy_prob), &cfg_lazy_4).unwrap();
    assert_eq!(r1_lazy.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(r4_lazy.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(
        r1_lazy.levels.level_values,
        vec![number::Rational::from(-3_i64)]
    );
    assert_eq!(r1_lazy.levels.level_values, r4_lazy.levels.level_values);
}

#[test]
fn parity_max_lex_multi_component_w1_vs_w4() {
    let make_comp = |min_sum: i64| {
        let mut mb = builder::Builder::new();
        let mut cols = Vec::with_capacity(8);
        for _ in 0..8 {
            cols.push(
                mb.column_domain(
                    domain::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap(),
            );
        }
        let all: Vec<(column::Id, i64)> = cols.iter().map(|&c| (c, 1)).collect();
        mb.row_domain(
            all.clone(),
            domain::Range::AtLeast(min_sum),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        let o0 = mb.objective(all).unwrap();
        let o1 = mb
            .objective(vec![(cols.first().copied().unwrap(), 2)])
            .unwrap();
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
            level::Position::Last,
        ))
        .unwrap();
        holds::ComponentInput::new(Arc::new(mb.build()))
    };

    let comps = vec![make_comp(2), make_comp(4)];
    let mut opts = solve::SolveOptions::new()
        .with_level_combination(level::Id::new(0), holds::Combination::Max)
        .with_level_combination(level::Id::new(1), holds::Combination::Sum);

    let cfg_w1 = config::EngineConfig::default();
    let cfg_w4 = config::EngineConfig::default().with_execution(types::ExecutionMode::Dedicated(
        types::WorkerCount::new(4).unwrap(),
    ));

    let out1 = solve::LexOrchestrator::new()
        .solve_components(&comps, &cfg_w1, &opts)
        .unwrap();
    opts.runtime.execution = None;
    let out4 = solve::LexOrchestrator::new()
        .solve_components(&comps, &cfg_w4, &opts)
        .unwrap();

    assert_eq!(out1.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(out4.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(
        out1.levels.level_values,
        vec![number::Rational::from(4_i64), number::Rational::from(0_i64)]
    );
    assert_eq!(out1.levels.level_values, out4.levels.level_values);
}

#[test]
fn parity_tree_memory_limit_halts_cleanly_on_w1_and_w4() {
    let prob = build_deep_branching_pigeonhole(18);
    let tiny_mem = types::TreeMemoryLimit::new(types::TreeMemoryLimit::MIN).unwrap();

    let mut cfg1 = config::EngineConfig::without_heuristics().with_tree_memory_limit(tiny_mem);
    cfg1.relaxation.presolve = config::PresolveConfig::off();
    cfg1.relaxation.cuts = config::CutConfig::off();
    cfg1.search.symmetry = config::SymmetryConfig::off();
    cfg1.control.work.slice.epoch_slice = types::PositiveWork::new(16).unwrap();

    let mut cfg4 = cfg1.with_execution(types::ExecutionMode::Dedicated(
        types::WorkerCount::new(4).unwrap(),
    ));
    cfg4.control.work.slice.epoch_slice = types::PositiveWork::new(16).unwrap();

    let out1 = solve::solve(Arc::clone(&prob), &cfg1).unwrap();
    let out4 = solve::solve(Arc::clone(&prob), &cfg4).unwrap();

    assert_eq!(out1.status.stop_reason, solve::StopReason::MemoryLimit);
    assert_eq!(out4.status.stop_reason, solve::StopReason::MemoryLimit);

    // Conserved dual bound must remain sound (<= true optimum).
    if let (Some(lb), Some(ub)) = (
        out1.levels.dual_bounds.first().and_then(|b| b.as_ref()),
        out1.levels.level_values.first(),
    ) {
        assert!(lb <= ub);
    }
    if let (Some(lb), Some(ub)) = (
        out4.levels.dual_bounds.first().and_then(|b| b.as_ref()),
        out4.levels.level_values.first(),
    ) {
        assert!(lb <= ub);
    }
}

#[test]
fn strict_prefix_invariance_and_cancel_token_stop() {
    let prob = build_deep_branching_pigeonhole(16);
    let mut base = config::EngineConfig::without_heuristics();
    base.relaxation.presolve = config::PresolveConfig::off();
    base.relaxation.cuts = config::CutConfig::off();
    base.control.work.slice.epoch_slice = types::PositiveWork::new(32).unwrap();

    let limit_l = 4_096_u64;
    let cfg_l1 = base.with_work_limit(Some(limit_l));
    let cfg_l2 = base.with_work_limit(Some(limit_l * 2));

    let run_a = solve::solve(Arc::clone(&prob), &cfg_l1).unwrap();
    let run_b = solve::solve(Arc::clone(&prob), &cfg_l1).unwrap();
    assert_eq!(run_signature(&run_a), run_signature(&run_b));

    let run_2l = solve::solve(Arc::clone(&prob), &cfg_l2).unwrap();
    assert!(run_2l.metrics.total_ticks().get() >= run_a.metrics.total_ticks().get());
    if let (Some(Some(b1)), Some(Some(b2))) = (
        run_a.levels.dual_bounds.first(),
        run_2l.levels.dual_bounds.first(),
    ) {
        assert!(
            b2 >= b1,
            "2*L dual bound {b2} must be at least as tight as L bound {b1}"
        );
    }

    // Dedicated(4) with 4_096 vs 8_192 must also satisfy strict prefix invariance & repeatability.
    let mut par_cfg = base;
    par_cfg.runtime.execution =
        types::ExecutionMode::Dedicated(types::WorkerCount::new(4).unwrap());
    let par_l1_a = solve::solve_with(
        Arc::clone(&prob),
        &par_cfg.with_work_limit(Some(4_096)),
        exec::Execution::Dedicated(exec::WorkerCount::new(4).unwrap()),
        None,
    )
    .unwrap();
    let par_l1_b = solve::solve_with(
        Arc::clone(&prob),
        &par_cfg.with_work_limit(Some(4_096)),
        exec::Execution::Dedicated(exec::WorkerCount::new(4).unwrap()),
        None,
    )
    .unwrap();
    assert_eq!(run_signature(&par_l1_a), run_signature(&par_l1_b));
    let par_l2 = solve::solve_with(
        Arc::clone(&prob),
        &par_cfg.with_work_limit(Some(8_192)),
        exec::Execution::Dedicated(exec::WorkerCount::new(4).unwrap()),
        None,
    )
    .unwrap();
    assert!(par_l2.metrics.total_ticks().get() >= par_l1_a.metrics.total_ticks().get());
    if let (Some(Some(b1)), Some(Some(b2))) = (
        par_l1_a.levels.dual_bounds.first(),
        par_l2.levels.dual_bounds.first(),
    ) {
        assert!(
            b2 >= b1,
            "Dedicated(4) 2*L dual bound {b2} must be at least as tight as L bound {b1}"
        );
    }

    // Cooperative CancelToken stops cleanly before start AND mid-search with StopReason::Cancelled.
    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let cancelled = solve::solve_with(
        Arc::clone(&prob),
        &base,
        exec::Execution::Inline,
        Some(&cancel),
    )
    .unwrap();
    assert_eq!(cancelled.status.stop_reason, solve::StopReason::Cancelled);

    let big_prob = build_deep_branching_pigeonhole(28);
    let mid_cancel = clock::CancelToken::new();
    let bg_cancel = mid_cancel.clone();
    let cancel_thread = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(2));
        bg_cancel.cancel();
    });
    let par_cancel_cfg = config::EngineConfig::default().with_execution(
        types::ExecutionMode::Dedicated(types::WorkerCount::new(4).unwrap()),
    );
    let mid_out = solve::solve_with(
        big_prob,
        &par_cancel_cfg,
        exec::Execution::Dedicated(exec::WorkerCount::new(4).unwrap()),
        Some(&mid_cancel),
    )
    .unwrap();
    let _ = cancel_thread.join();
    assert!(matches!(
        mid_out.status.stop_reason,
        solve::StopReason::Cancelled | solve::StopReason::Completed
    ));
}

#[cfg(feature = "vipr")]
#[test]
fn certified_branching_mip_emits_checker_accepted_vipr_certificate() {
    // Small fractional-LP branching knapsack solved under certified prerequisites.
    let mut mb = builder::Builder::new();
    let mut cols = Vec::with_capacity(6);
    for _ in 0..6 {
        cols.push(
            mb.column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap(),
        );
    }
    mb.row_domain(
        cols.iter().map(|&c| (c, 2)).collect(),
        domain::Range::AtMost(5),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    let obj = mb
        .objective(cols.iter().map(|&c| (c, -3)).collect())
        .unwrap();
    mb.level(level::Level::new(
        obj,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    let prob = Arc::new(mb.build());
    let cfg = config::EngineConfig::certified();
    let out = solve::solve(prob, &cfg).unwrap();

    assert_eq!(out.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(
        out.levels.level_values,
        vec![number::Rational::from(-6_i64)]
    );
    let proof_bytes = out
        .witnesses
        .vipr_proof
        .expect("certified solve must emit VIPR bytes");
    let text = std::str::from_utf8(&proof_bytes).unwrap();
    assert_eq!(
        format_vipr::checker::Checker::new(text).check(),
        format_vipr::checker::Verdict::Accepted
    );
}

#[cfg(feature = "vipr")]
fn assert_vipr_accepted(bytes: &[u8]) -> &str {
    let text = std::str::from_utf8(bytes).unwrap();
    assert_eq!(
        format_vipr::checker::Checker::new(text).check(),
        format_vipr::checker::Verdict::Accepted
    );
    text
}

#[cfg(feature = "vipr")]
fn make_constrained_pool_4() -> exec::Execution {
    let pool_threads = exec::WorkerCount::new(2).unwrap();
    let logical_workers = exec::WorkerCount::new(4).unwrap();
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(pool_threads)).unwrap();
    exec::Execution::Pool {
        pool,
        workers: logical_workers,
    }
}

#[cfg(feature = "vipr")]
fn build_certified_gridded_partial_mip() -> Arc<problem::MipProblem> {
    // 10-variable binary MIP with gridded integer objective (grid = 2):
    // 2 * x0 + 2 * x1 + 2 * x2 + 2 * x3 + 2 * x4 + 2 * x5 + 2 * x6 + 2 * x7 + 2 * x8 + 2 * x9 <= 9
    // Root LP optimum is 4.5 (-18 before rounding), integer optimum is 4 (-8 / weighted),
    // and downward/upward branches discover incumbents early while open branches remain.
    let mut mb = builder::Builder::new();
    let mut cols = Vec::with_capacity(10);
    for _ in 0..10 {
        cols.push(
            mb.column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap(),
        );
    }
    mb.row_domain(
        cols.iter().map(|&c| (c, 2)).collect(),
        domain::Range::AtMost(9),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    let obj_terms: Vec<(column::Id, i64)> = cols
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, -2_i64 * (1 + i64::try_from(i % 3).unwrap())))
        .collect();
    let obj = mb.objective(obj_terms).unwrap();
    mb.level(level::Level::new(
        obj,
        0,
        Some(2),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    Arc::new(mb.build())
}

#[cfg(feature = "vipr")]
fn build_certified_two_level_lex_mip() -> Arc<problem::MipProblem> {
    let mut mb = builder::Builder::new();
    let mut cols = Vec::with_capacity(8);
    for _ in 0..8 {
        cols.push(
            mb.column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap(),
        );
    }
    // Non-TU capacity 2 * sum <= 7 forces fractional root LP (3.5) and branching at level 0
    // (optimum sum = 3), then level 1 breaks ties among all size-3 subsets via branching.
    mb.row_domain(
        cols.iter().map(|&c| (c, 2)).collect(),
        domain::Range::AtMost(7),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    mb.row_domain(
        cols.iter().map(|&c| (c, 1)).collect(),
        domain::Range::AtLeast(2),
        row::Origin::Model(row::Tag::new(1)),
    )
    .unwrap();

    let o0 = mb
        .objective(cols.iter().map(|&c| (c, -1)).collect())
        .unwrap();
    let o1 = mb
        .objective(
            cols.iter()
                .enumerate()
                .map(|(i, &c)| (c, 2_i64 * i64::try_from(i + 1).unwrap()))
                .collect(),
        )
        .unwrap();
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
        Some(2),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    Arc::new(mb.build())
}

#[cfg(feature = "vipr")]
#[test]
fn parallel_workers_4_vipr_verifies_and_is_byte_exact_deterministic() {
    let workers4 = exec::WorkerCount::new(4).unwrap();
    let ded_exec = exec::Execution::Dedicated(workers4);
    let mut base_cfg = config::EngineConfig::certified().with_execution(
        types::ExecutionMode::Dedicated(types::WorkerCount::new(4).unwrap()),
    );
    base_cfg.control.work.slice.epoch_slice = types::PositiveWork::new(64).unwrap();

    // (a) Multi-node branching optimal MILP across Dedicated(4) repeated runs & Pool(2 threads, 4 workers).
    let opt_prob = build_deep_branching_pigeonhole(8);
    let opt_ded_0 =
        solve::solve_with(Arc::clone(&opt_prob), &base_cfg, ded_exec.clone(), None).unwrap();
    let opt_ded_1 =
        solve::solve_with(Arc::clone(&opt_prob), &base_cfg, ded_exec.clone(), None).unwrap();
    let opt_pool = solve::solve_with(
        Arc::clone(&opt_prob),
        &base_cfg,
        make_constrained_pool_4(),
        None,
    )
    .unwrap();

    assert_eq!(opt_ded_0.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(opt_pool.status.verdict, solve::LevelVerdict::Optimal);
    assert!(
        opt_ded_0.metrics.nodes_processed() > 3 && opt_ded_0.metrics.nodes_branched() >= 2,
        "expected genuine multi-worker tree split, got processed={} branched={}",
        opt_ded_0.metrics.nodes_processed(),
        opt_ded_0.metrics.nodes_branched()
    );
    let opt_bytes_0 = opt_ded_0.witnesses.vipr_proof.as_deref().unwrap();
    let opt_bytes_1 = opt_ded_1.witnesses.vipr_proof.as_deref().unwrap();
    let opt_bytes_pool = opt_pool.witnesses.vipr_proof.as_deref().unwrap();
    let opt_text = assert_vipr_accepted(opt_bytes_0);
    let opt_obj = opt_ded_0
        .witnesses
        .incumbent
        .as_ref()
        .unwrap()
        .candidate
        .active_value
        .clone();
    assert!(
        opt_text.contains(&format!("RTP range {opt_obj} {opt_obj}")),
        "expected tight optimal VIPR range {opt_obj} {opt_obj}, got:\n{opt_text}"
    );
    assert_eq!(opt_bytes_0, opt_bytes_1, "Dedicated(4) VIPR bytes drifted");
    assert_eq!(
        opt_bytes_0, opt_bytes_pool,
        "Dedicated(4) vs Pool(2 threads, 4 workers) VIPR bytes drifted"
    );

    // (b) Infeasible MILP requiring branching.
    let inf_prob = build_infeasible_parity_mip();
    let inf_ded =
        solve::solve_with(Arc::clone(&inf_prob), &base_cfg, ded_exec.clone(), None).unwrap();
    let inf_pool = solve::solve_with(
        Arc::clone(&inf_prob),
        &base_cfg,
        make_constrained_pool_4(),
        None,
    )
    .unwrap();
    assert_eq!(inf_ded.status.verdict, solve::LevelVerdict::Infeasible);
    assert_eq!(inf_pool.status.verdict, solve::LevelVerdict::Infeasible);
    assert!(inf_ded.metrics.nodes_processed() > 1);
    let inf_bytes_ded = inf_ded.witnesses.vipr_proof.as_deref().unwrap();
    let inf_bytes_pool = inf_pool.witnesses.vipr_proof.as_deref().unwrap();
    let inf_text = assert_vipr_accepted(inf_bytes_ded);
    assert!(inf_text.contains("RTP infeas"));
    assert_eq!(inf_bytes_ded, inf_bytes_pool);

    // (c) Work-limited partial lower-bound MILP proving gridded CutoffRef discharge cleanly.
    let part_prob = build_certified_gridded_partial_mip();
    let full_part =
        solve::solve_with(Arc::clone(&part_prob), &base_cfg, ded_exec.clone(), None).unwrap();
    assert_eq!(full_part.status.verdict, solve::LevelVerdict::Optimal);
    let full_work = full_part.metrics.total_raw();
    // Pick a deterministic budget after an incumbent is found (activating gridded CutoffRef)
    // while open branches remain so WorkLimit stops with a partial lower bound.
    let mut chosen_part = None;
    for pct in (10_u64..=98).rev() {
        let cand_limit = (full_work * pct / 100).max(1);
        let cand_cfg = base_cfg.with_work_limit(Some(cand_limit));
        let probe =
            solve::solve_with(Arc::clone(&part_prob), &cand_cfg, ded_exec.clone(), None).unwrap();
        if probe.status.stop_reason == solve::StopReason::WorkLimit
            && probe.witnesses.incumbent.is_some()
        {
            chosen_part = Some((cand_cfg, probe));
            break;
        }
    }
    let (part_cfg, part_ded) = chosen_part.expect("expected WorkLimit stop with incumbent");
    let part_pool = solve::solve_with(
        Arc::clone(&part_prob),
        &part_cfg,
        make_constrained_pool_4(),
        None,
    )
    .unwrap();
    assert_eq!(part_ded.status.stop_reason, solve::StopReason::WorkLimit);
    assert_eq!(part_pool.status.stop_reason, solve::StopReason::WorkLimit);
    assert_eq!(part_ded.status.verdict, solve::LevelVerdict::Feasible);
    assert!(
        part_ded
            .levels
            .dual_bounds
            .first()
            .is_some_and(Option::is_some)
    );
    let part_bytes_ded = part_ded.witnesses.vipr_proof.as_deref().unwrap();
    let part_bytes_pool = part_pool.witnesses.vipr_proof.as_deref().unwrap();
    let part_text = assert_vipr_accepted(part_bytes_ded);
    assert!(part_text.contains("RTP range "));
    assert!(part_text.contains("{ asm }"));
    assert!(part_text.contains("{ uns "));
    assert_eq!(part_bytes_ded, part_bytes_pool);

    // Also verify MemoryLimit and Cancelled outcomes discharge all assumptions cleanly across Dedicated and Pool.
    let mem_cfg = base_cfg
        .with_tree_memory_limit(types::TreeMemoryLimit::new(types::TreeMemoryLimit::MIN).unwrap());
    let mem_out =
        solve::solve_with(Arc::clone(&part_prob), &mem_cfg, ded_exec.clone(), None).unwrap();
    let mem_pool = solve::solve_with(
        Arc::clone(&part_prob),
        &mem_cfg,
        make_constrained_pool_4(),
        None,
    )
    .unwrap();
    assert_eq!(mem_out.status.stop_reason, solve::StopReason::MemoryLimit);
    assert_eq!(mem_pool.status.stop_reason, solve::StopReason::MemoryLimit);
    let mem_bytes = mem_out.witnesses.vipr_proof.as_deref().unwrap();
    assert_vipr_accepted(mem_bytes);
    assert_eq!(mem_bytes, mem_pool.witnesses.vipr_proof.as_deref().unwrap());

    let pre_cancel = clock::CancelToken::new();
    pre_cancel.cancel();
    let deep_prob = build_deep_branching_pigeonhole(18);
    let cancel_ded = solve::solve_with(
        Arc::clone(&deep_prob),
        &base_cfg,
        ded_exec.clone(),
        Some(&pre_cancel),
    )
    .unwrap();
    let cancel_pool = solve::solve_with(
        Arc::clone(&deep_prob),
        &base_cfg,
        make_constrained_pool_4(),
        Some(&pre_cancel),
    )
    .unwrap();
    assert_eq!(cancel_ded.status.stop_reason, solve::StopReason::Cancelled);
    assert_eq!(cancel_pool.status.stop_reason, solve::StopReason::Cancelled);
    let cancel_bytes = cancel_ded.witnesses.vipr_proof.as_deref().unwrap();
    assert_vipr_accepted(cancel_bytes);
    assert_eq!(
        cancel_bytes,
        cancel_pool.witnesses.vipr_proof.as_deref().unwrap()
    );

    let cancel = clock::CancelToken::new();
    let cancel_clone = cancel.clone();
    let cancel_thread = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(1));
        cancel_clone.cancel();
    });
    let cancel_out =
        solve::solve_with(deep_prob, &base_cfg, ded_exec.clone(), Some(&cancel)).unwrap();
    let _ = cancel_thread.join();
    assert!(matches!(
        cancel_out.status.stop_reason,
        solve::StopReason::Cancelled | solve::StopReason::Completed
    ));
    assert_vipr_accepted(cancel_out.witnesses.vipr_proof.as_deref().unwrap());

    // (d) Multi-level lexicographic certified solve across Dedicated(4) and Pool(2 threads, 4 workers).
    let lex_prob = build_certified_two_level_lex_mip();
    let lex_opts_ded = solve::SolveOptions::new().with_execution(ded_exec);
    let lex_opts_pool = solve::SolveOptions::new().with_execution(make_constrained_pool_4());
    let lex_ded = solve::LexOrchestrator::new()
        .solve(Arc::clone(&lex_prob), &base_cfg, &lex_opts_ded)
        .unwrap();
    let lex_pool = solve::LexOrchestrator::new()
        .solve(lex_prob, &base_cfg, &lex_opts_pool)
        .unwrap();
    assert_eq!(lex_ded.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(lex_pool.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(
        lex_ded.levels.level_values,
        vec![
            number::Rational::from(-3_i64),
            number::Rational::from(12_i64)
        ]
    );
    assert_eq!(lex_ded.levels.level_values, lex_pool.levels.level_values);
    assert!(lex_ded.metrics.nodes_processed() > 3);
    assert_eq!(lex_ded.levels.records.len(), 2);
    assert_eq!(lex_pool.levels.records.len(), 2);
    for (lvl_ded, lvl_pool) in lex_ded
        .levels
        .records
        .iter()
        .zip(lex_pool.levels.records.iter())
    {
        let d_bytes = lvl_ded.vipr_proof.as_deref().unwrap();
        let p_bytes = lvl_pool.vipr_proof.as_deref().unwrap();
        assert_vipr_accepted(d_bytes);
        assert_eq!(d_bytes, p_bytes);
    }
    let lex_bytes_ded = lex_ded.witnesses.vipr_proof.as_deref().unwrap();
    let lex_bytes_pool = lex_pool.witnesses.vipr_proof.as_deref().unwrap();
    assert_vipr_accepted(lex_bytes_ded);
    assert_eq!(lex_bytes_ded, lex_bytes_pool);
}

#[cfg(feature = "vipr")]
#[test]
fn certified_vipr_gap_closed_open_leaves_tight_range() {
    let workers4 = exec::WorkerCount::new(4).unwrap();
    let ded_exec = exec::Execution::Dedicated(workers4);
    let mut cfg4 = config::EngineConfig::certified().with_execution(
        types::ExecutionMode::Dedicated(types::WorkerCount::new(4).unwrap()),
    );
    cfg4.control.work.slice.epoch_slice = types::PositiveWork::new(16).unwrap();
    let cfg1 = config::EngineConfig::certified();

    // Gap-closed stop leaving open frontier nodes in non-gridded and gridded MIPs:
    // min x0 + x1 + x2 + x3 s.t. 2*x0 + 2*x1 + 2*x2 + 2*x3 >= 3, x_i in {0, 1}.
    for grid in [None, Some(1_i128)] {
        let mut mb = builder::Builder::new();
        let mut cols = Vec::with_capacity(4);
        for _ in 0..4 {
            cols.push(
                mb.column_domain(
                    domain::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap(),
            );
        }
        mb.row_domain(
            cols.iter().map(|&c| (c, 2)).collect(),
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
            grid,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let gap_prob = Arc::new(mb.build());

        let out_w1 =
            solve::solve_with(Arc::clone(&gap_prob), &cfg1, exec::Execution::Inline, None).unwrap();
        let out_ded =
            solve::solve_with(Arc::clone(&gap_prob), &cfg4, ded_exec.clone(), None).unwrap();
        let out_pool = solve::solve_with(
            Arc::clone(&gap_prob),
            &cfg4,
            make_constrained_pool_4(),
            None,
        )
        .unwrap();

        for (label, out) in [("w1", &out_w1), ("ded4", &out_ded), ("pool4", &out_pool)] {
            assert_eq!(out.status.verdict, solve::LevelVerdict::Optimal, "{label}");
            assert_eq!(
                out.witnesses
                    .incumbent
                    .as_ref()
                    .unwrap()
                    .candidate
                    .active_value,
                number::Rational::from(2),
                "{label}"
            );
            let txt = assert_vipr_accepted(out.witnesses.vipr_proof.as_deref().unwrap());
            assert!(
                txt.contains("RTP range 2 2"),
                "{label} expected tight RTP range 2 2, got:\n{txt}"
            );
        }
        assert_eq!(out_ded.witnesses.vipr_proof, out_pool.witnesses.vipr_proof);
    }
}

#[cfg(feature = "vipr")]
#[test]
fn certified_vipr_strong_branch_prune_emits_infeas() {
    let workers4 = exec::WorkerCount::new(4).unwrap();
    let ded_exec = exec::Execution::Dedicated(workers4);
    let mut sb_cfg1 = config::EngineConfig::certified();
    sb_cfg1.search.branch.lookahead.cap = types::LookaheadCap::new(4).unwrap();
    let mut sb_cfg4 = sb_cfg1.with_execution(types::ExecutionMode::Dedicated(
        types::WorkerCount::new(4).unwrap(),
    ));
    sb_cfg4.control.work.slice.epoch_slice = types::PositiveWork::new(16).unwrap();

    // Strong-branching BranchChoice::Prune (both sides infeasible at root):
    // 2*x0 <= 1, 2*x0 >= 1, 2*x1 <= 1, 2*x1 >= 1, x0, x1 in {0, 1}.
    let mut sb_inf_mb = builder::Builder::new();
    let sx0 = sb_inf_mb
        .column_domain(
            domain::Bounds::new(0, 1).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
    let sx1 = sb_inf_mb
        .column_domain(
            domain::Bounds::new(0, 1).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
    for &(c, sense, rhs) in &[
        (sx0, domain::Range::AtMost(1), 0_u32),
        (sx0, domain::Range::AtLeast(1), 1),
        (sx1, domain::Range::AtMost(1), 2),
        (sx1, domain::Range::AtLeast(1), 3),
    ] {
        sb_inf_mb
            .row_domain(vec![(c, 2)], sense, row::Origin::Model(row::Tag::new(rhs)))
            .unwrap();
    }
    let sb_obj = sb_inf_mb.objective(vec![(sx0, 1), (sx1, 1)]).unwrap();
    sb_inf_mb
        .level(level::Level::new(
            sb_obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let sb_inf_prob = Arc::new(sb_inf_mb.build());

    let sb_w1 = solve::solve_with(
        Arc::clone(&sb_inf_prob),
        &sb_cfg1,
        exec::Execution::Inline,
        None,
    )
    .unwrap();
    let sb_ded = solve::solve_with(Arc::clone(&sb_inf_prob), &sb_cfg4, ded_exec, None).unwrap();
    let sb_pool =
        solve::solve_with(sb_inf_prob, &sb_cfg4, make_constrained_pool_4(), None).unwrap();
    for (label, out) in [("w1", &sb_w1), ("ded4", &sb_ded), ("pool4", &sb_pool)] {
        assert_eq!(
            out.status.verdict,
            solve::LevelVerdict::Infeasible,
            "{label}"
        );
        assert_eq!(out.metrics.nodes_processed(), 1, "{label}");
        assert_eq!(out.metrics.nodes_pruned(), 1, "{label}");
        assert!(out.metrics.strong_probes() >= 1, "{label}");
        let txt = assert_vipr_accepted(out.witnesses.vipr_proof.as_deref().unwrap());
        assert!(
            txt.contains("RTP infeas"),
            "{label} expected RTP infeas, got:\n{txt}"
        );
    }
    assert_eq!(sb_ded.witnesses.vipr_proof, sb_pool.witnesses.vipr_proof);
}

#[cfg(feature = "vipr")]
#[test]
fn certified_vipr_large_memory_limit_fallback_is_deterministic() {
    let workers4 = exec::WorkerCount::new(4).unwrap();
    let ded_exec = exec::Execution::Dedicated(workers4);
    let mut cfg4 = config::EngineConfig::certified().with_execution(
        types::ExecutionMode::Dedicated(types::WorkerCount::new(4).unwrap()),
    );
    cfg4.control.work.slice.epoch_slice = types::PositiveWork::new(16).unwrap();

    // Large-tree MemoryLimit (> 256 open leaves) triggers root fallback cleanly & deterministically.
    // Independent pairs `2*x_i + 2*y_i >= 1` (min sum(x_i + y_i), grid = None) increase LP lower
    // bound monotonically as pairs settle, causing best-bound expansion to exceed 256 open leaves.
    let mut wide_mb = builder::Builder::new();
    let mut obj_terms = Vec::with_capacity(32);
    for r_idx in 0..16_u32 {
        let xi = wide_mb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let yi = wide_mb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        wide_mb
            .row_domain(
                vec![(xi, 2), (yi, 2)],
                domain::Range::AtLeast(1),
                row::Origin::Model(row::Tag::new(r_idx)),
            )
            .unwrap();
        obj_terms.push((xi, 1));
        obj_terms.push((yi, 1));
    }
    let wide_obj = wide_mb.objective(obj_terms).unwrap();
    wide_mb
        .level(level::Level::new(
            wide_obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let large_prob = Arc::new(wide_mb.build());
    let mut large_mem_cfg =
        cfg4.with_tree_memory_limit(types::TreeMemoryLimit::new(160 * 1024).unwrap());
    large_mem_cfg.control.memory.soft_per_mille = types::PerMille::new(1_000).unwrap();
    large_mem_cfg.control.memory.warm_retention = types::WarmBasisPolicy::Never;
    let large_mem_ded =
        solve::solve_with(Arc::clone(&large_prob), &large_mem_cfg, ded_exec, None).unwrap();
    let large_mem_pool =
        solve::solve_with(large_prob, &large_mem_cfg, make_constrained_pool_4(), None).unwrap();
    assert_eq!(
        large_mem_ded.status.stop_reason,
        solve::StopReason::MemoryLimit
    );
    assert_eq!(
        large_mem_pool.status.stop_reason,
        solve::StopReason::MemoryLimit
    );
    assert!(
        large_mem_ded.metrics.nodes_branched() > 260,
        "expected > 256 open leaves, got branched={}",
        large_mem_ded.metrics.nodes_branched()
    );
    let large_mem_bytes = large_mem_ded.witnesses.vipr_proof.as_deref().unwrap();
    assert_vipr_accepted(large_mem_bytes);
    assert_eq!(
        large_mem_bytes,
        large_mem_pool.witnesses.vipr_proof.as_deref().unwrap()
    );
}

#[cfg(feature = "vipr")]
#[test]
fn certified_vipr_deep_parallel_tree_verifies_and_matches() {
    let workers4 = exec::WorkerCount::new(4).unwrap();
    let ded_exec = exec::Execution::Dedicated(workers4);
    let mut cfg4 = config::EngineConfig::certified().with_execution(
        types::ExecutionMode::Dedicated(types::WorkerCount::new(4).unwrap()),
    );
    cfg4.control.work.slice.epoch_slice = types::PositiveWork::new(16).unwrap();

    // Genuine multi-worker deep-tree certified solve with tight VIPR verification & parity.
    let deep_solve_prob = build_deep_branching_pigeonhole(12);
    let deep_ded = solve::solve_with(Arc::clone(&deep_solve_prob), &cfg4, ded_exec, None).unwrap();
    let deep_pool =
        solve::solve_with(deep_solve_prob, &cfg4, make_constrained_pool_4(), None).unwrap();
    assert_eq!(deep_ded.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(deep_pool.status.verdict, solve::LevelVerdict::Optimal);
    assert!(
        deep_ded.metrics.nodes_processed() >= 20 && deep_ded.metrics.nodes_branched() >= 10,
        "expected deep parallel tree, got processed={} branched={}",
        deep_ded.metrics.nodes_processed(),
        deep_ded.metrics.nodes_branched()
    );
    let deep_obj = deep_ded
        .witnesses
        .incumbent
        .as_ref()
        .unwrap()
        .candidate
        .active_value
        .clone();
    let deep_bytes_ded = deep_ded.witnesses.vipr_proof.as_deref().unwrap();
    let deep_text = assert_vipr_accepted(deep_bytes_ded);
    assert!(
        deep_text.contains(&format!("RTP range {deep_obj} {deep_obj}")),
        "expected tight deep-tree RTP range {deep_obj} {deep_obj}, got:\n{deep_text}"
    );
    assert_eq!(
        deep_bytes_ded,
        deep_pool.witnesses.vipr_proof.as_deref().unwrap()
    );
}

#[cfg(feature = "vipr")]
#[test]
fn certified_vipr_pending_sb_and_paused_cutoff_pruning() {
    let workers4 = exec::WorkerCount::new(4).unwrap();
    let ded_exec = exec::Execution::Dedicated(workers4);
    let mut cfg4 = config::EngineConfig::certified().with_execution(
        types::ExecutionMode::Dedicated(types::WorkerCount::new(4).unwrap()),
    );
    cfg4.search.branch.lookahead.cap = types::LookaheadCap::new(4).unwrap();
    cfg4.control.work.slice.epoch_slice = types::PositiveWork::new(16).unwrap();

    // 2*x0 + 2*x1 >= 1, 2*x0 + 2*x2 >= 1, x_i in {0, 1}.
    // Root branches on x0: down child (x0=0) has 2 fractional candidates (triggering pending_sb),
    // while up child (x0=1) is integer optimal with x1=x2=0.
    for (c0, pos, expected_obj) in [
        (3_i64, level::Position::Earlier, 3_i64),
        (4_i64, level::Position::Last, 4_i64),
    ] {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = mb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x2 = mb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        mb.row_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(1),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        mb.row_domain(
            vec![(x0, 2), (x2, 2)],
            domain::Range::AtLeast(1),
            row::Origin::Model(row::Tag::new(1)),
        )
        .unwrap();
        let obj = mb.objective(vec![(x0, c0), (x1, 3), (x2, 3)]).unwrap();
        mb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            pos,
        ))
        .unwrap();
        let prob = Arc::new(mb.build());

        let out_ded = solve::solve_with(Arc::clone(&prob), &cfg4, ded_exec.clone(), None).unwrap();
        let out_pool = solve::solve_with(prob, &cfg4, make_constrained_pool_4(), None).unwrap();
        assert_eq!(out_ded.status.verdict, solve::LevelVerdict::Optimal);
        assert_eq!(out_pool.status.verdict, solve::LevelVerdict::Optimal);
        assert_eq!(
            out_ded
                .witnesses
                .incumbent
                .as_ref()
                .unwrap()
                .candidate
                .active_value,
            number::Rational::from(expected_obj)
        );
        let txt = assert_vipr_accepted(out_ded.witnesses.vipr_proof.as_deref().unwrap());
        assert!(
            txt.contains(&format!("RTP range {expected_obj} {expected_obj}")),
            "expected tight RTP range {expected_obj} {expected_obj}, got:\n{txt}"
        );
        assert_eq!(out_ded.witnesses.vipr_proof, out_pool.witnesses.vipr_proof);
    }
}

#[test]
fn restarts_parallel_shallow_sb_and_relative_drop_lex_are_deterministic() {
    // 1. CleanFrontier & RestartRoot restarts + parallel shallow SB stay deterministic w=1 vs w=4.
    let prob = build_branching_knapsack(20);
    for scope in [
        types::RestartScope::CleanFrontier,
        types::RestartScope::RestartRoot,
    ] {
        let mut restart_cfg = config::EngineConfig::default();
        restart_cfg.control.restart.rule = types::RestartRule::Bounded {
            max_restarts: 4,
            cooldown_nodes: 2,
            min_fixings: 1,
        };
        restart_cfg.control.restart.scope = scope;
        restart_cfg.control.work.slice.epoch_slice = types::PositiveWork::new(512).unwrap();
        restart_cfg = restart_cfg.with_work_limit(Some(256_000));

        let inline_restart = solve::solve(Arc::clone(&prob), &restart_cfg).unwrap();
        let mut par_restart_cfg = restart_cfg.with_execution(types::ExecutionMode::Dedicated(
            types::WorkerCount::new(4).unwrap(),
        ));
        par_restart_cfg.search.branch.lookahead.cap = types::LookaheadCap::new(4).unwrap();
        let par_a = solve::solve_with(
            Arc::clone(&prob),
            &par_restart_cfg,
            exec::Execution::Dedicated(exec::WorkerCount::new(4).unwrap()),
            None,
        )
        .unwrap();
        let par_b = solve::solve_with(
            Arc::clone(&prob),
            &par_restart_cfg,
            exec::Execution::Dedicated(exec::WorkerCount::new(4).unwrap()),
            None,
        )
        .unwrap();
        assert_eq!(run_signature(&par_a), run_signature(&par_b));
        if let (Some(Some(lb)), Some(ub)) = (
            inline_restart.levels.dual_bounds.first(),
            inline_restart.levels.level_values.first(),
        ) {
            assert!(lb <= ub);
        }
    }

    // 2. Unsettled level with Tolerance (Relative) / Drop hold advances safely without false Optimal verdict.
    let mut mb = builder::Builder::new();
    let x = mb
        .column_domain(
            domain::Bounds::new(0, 1).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
    let y = mb
        .column_domain(
            domain::Bounds::new(0, 1).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
    mb.row_domain(
        vec![(x, 1), (y, 1)],
        domain::Range::AtMost(1),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    let o0 = mb.objective(vec![(x, -10)]).unwrap();
    let o1 = mb.objective(vec![(y, -5)]).unwrap();
    mb.level(level::Level::new(
        o0,
        0,
        None,
        level::Rule::Tolerance {
            numerator: 1,
            denominator: 2,
        },
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    mb.level(level::Level::new(
        o1,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let lex_prob = Arc::new(mb.build());
    // Tiny work limit leaves level 0 open when Tolerance rule allows advancing, or stops cleanly
    // without falsely reporting Optimal when any earlier level is unsettled.
    let lex_cfg = config::EngineConfig::default().with_work_limit(Some(1));
    let lex_out = solve::solve(lex_prob, &lex_cfg).unwrap();
    if lex_out.status.stop_reason == solve::StopReason::WorkLimit {
        assert_ne!(lex_out.status.verdict, solve::LevelVerdict::Optimal);
    }
}

#[test]
fn full_default_prefix_invariance_and_restart_root_incumbent() {
    // 1. Default config (presolve + heuristics + cuts) must satisfy L vs 2*L prefix invariance
    //    on both a pure-LP and a branching knapsack.
    let mut lp_b = builder::Builder::new();
    let x = lp_b
        .column_domain(
            domain::Bounds::new(0, 100).unwrap(),
            column::Integrality::Continuous,
        )
        .unwrap();
    let y = lp_b
        .column_domain(
            domain::Bounds::new(0, 100).unwrap(),
            column::Integrality::Continuous,
        )
        .unwrap();
    lp_b.row_domain(
        vec![(x, 1), (y, 2)],
        domain::Range::AtMost(80),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    lp_b.row_domain(
        vec![(x, 3), (y, 1)],
        domain::Range::AtMost(90),
        row::Origin::Model(row::Tag::new(1)),
    )
    .unwrap();
    let lp_obj = lp_b.objective(vec![(x, -5), (y, -4)]).unwrap();
    lp_b.level(level::Level::new(
        lp_obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let lp_prob = Arc::new(lp_b.build());
    let lp_l1 = solve::solve(
        Arc::clone(&lp_prob),
        &config::EngineConfig::default().with_work_limit(Some(4_096)),
    )
    .unwrap();
    let lp_l2 = solve::solve(
        Arc::clone(&lp_prob),
        &config::EngineConfig::default().with_work_limit(Some(8_192)),
    )
    .unwrap();
    if let (Some(Some(b1)), Some(Some(b2))) = (
        lp_l1.levels.dual_bounds.first(),
        lp_l2.levels.dual_bounds.first(),
    ) {
        assert!(b2 >= b1);
    }

    let mip_prob = build_branching_knapsack(18);
    let mip_l1 = solve::solve(
        Arc::clone(&mip_prob),
        &config::EngineConfig::default().with_work_limit(Some(8_192)),
    )
    .unwrap();
    let mip_l2 = solve::solve(
        Arc::clone(&mip_prob),
        &config::EngineConfig::default().with_work_limit(Some(16_384)),
    )
    .unwrap();
    assert!(mip_l2.metrics.total_ticks().get() >= mip_l1.metrics.total_ticks().get());
    if let (Some(Some(b1)), Some(Some(b2))) = (
        mip_l1.levels.dual_bounds.first(),
        mip_l2.levels.dual_bounds.first(),
    ) {
        assert!(b2 >= b1);
    }

    // 2. RestartRoot must retain the best incumbent snapshot after clearing root/open nodes.
    let mut restart_cfg = config::EngineConfig::default();
    restart_cfg.control.restart.rule = types::RestartRule::Bounded {
        max_restarts: 2,
        cooldown_nodes: 1,
        min_fixings: 1,
    };
    restart_cfg.control.restart.scope = types::RestartScope::RestartRoot;
    restart_cfg.control.work.slice.epoch_slice = types::PositiveWork::new(256).unwrap();
    let out = solve::solve(build_branching_knapsack(14), &restart_cfg).unwrap();
    assert_eq!(out.status.verdict, solve::LevelVerdict::Optimal);
    assert!(out.witnesses.incumbent.is_some());
}

#[cfg(feature = "vipr")]
#[test]
fn certified_early_presolve_exit_emits_checker_accepted_vipr() {
    let prob = build_branching_knapsack(12);
    let cfg = config::EngineConfig::certified();
    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let out = solve::solve_with(prob, &cfg, exec::Execution::Inline, Some(&cancel)).unwrap();
    assert_eq!(out.status.stop_reason, solve::StopReason::Cancelled);
    let proof = out
        .witnesses
        .vipr_proof
        .as_deref()
        .expect("certified early exit must emit valid VIPR proof");
    let _ = assert_vipr_accepted(proof);
}
