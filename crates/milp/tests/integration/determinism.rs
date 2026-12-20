//! Determinism integration tests proving bit-exact single-thread and multi-thread (`ThreadPool`)
//! repeatability, observer invariance, and strict work-budget prefix determinism (`L` vs `2*L`).

use std::thread;

use milp::{check, exact, exec, lazy, model, options, outcome};

use crate::support;

struct PairCapCut {
    vars: [model::Var; 2],
}

impl lazy::LazyCallback for PairCapCut {
    fn support(&self) -> &[model::Var] {
        &self.vars
    }

    fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
        let x = *self.vars.first().unwrap();
        let y = *self.vars.get(1).unwrap();
        if point.get(x).unwrap_or(0) + point.get(y).unwrap_or(0) > 1 {
            lazy::LazyVerdict::reject([lazy::LazyCut::le(x + y, 1)])
        } else {
            lazy::LazyVerdict::accept()
        }
    }
}

fn build_multi_knapsack_cover(n: usize) -> model::BuiltModel {
    let mut m = model::Model::new();
    let xs: Vec<model::Var> = (0..n).map(|_| m.bin_var().unwrap()).collect();

    for row in 0..4 {
        let lhs: model::LinearExpr = xs
            .iter()
            .enumerate()
            .map(|(j, &v)| (v, i64::try_from(1 + ((j * 3 + row * 5) % 9)).unwrap()))
            .collect();
        m.constrain(lhs.ge(i64::try_from(n * 2 + row).unwrap()))
            .unwrap();
    }
    let b0 = *xs.first().unwrap();
    let b1 = *xs.get(1).unwrap();
    let b2 = *xs.get(2).unwrap();
    m.constrain(b0.is_one().implies((b1 + b2).le(1))).unwrap();

    let obj0: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(j, &v)| (v, i64::try_from(10 + ((j * 7) % 13)).unwrap()))
        .collect();
    let obj1: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(j, &v)| (v, i64::try_from(3 + ((j * 2) % 5)).unwrap()))
        .collect();
    m.minimize_held(obj0, model::HoldRule::Exact).unwrap();
    m.add_level(model::Sense::Minimize, obj1, model::HoldRule::Exact)
        .unwrap();
    m.build().unwrap()
}

fn record_trace(
    built: &model::BuiltModel,
    opts: &options::Options,
) -> (outcome::Outcome, Vec<outcome::ProgressEvent>) {
    let mut events = Vec::new();
    let mut obs = outcome::FnObserver::new(|ev| events.push(ev.clone()));
    let out = built.solve_with(opts, &[], None, Some(&mut obs)).unwrap();
    (out, events)
}

fn non_terminal_prefix(events: &[outcome::ProgressEvent]) -> Vec<outcome::ProgressEvent> {
    events
        .iter()
        .filter(|ev| !matches!(ev, outcome::ProgressEvent::LevelSettled { .. }))
        .cloned()
        .collect()
}

fn work_stamp(ev: &outcome::ProgressEvent) -> Option<u64> {
    match ev {
        outcome::ProgressEvent::IncumbentAccepted { work_units, .. }
        | outcome::ProgressEvent::DualBoundImproved { work_units, .. }
        | outcome::ProgressEvent::EpochCommitted { work_units, .. } => Some(*work_units),
        _ => None,
    }
}

#[test]
fn progress_work_stamps_are_monotone_across_sizes() {
    let mut epochs_seen = 0_usize;
    for n in [8, 12, 16, 24, 32, 40] {
        let built = build_multi_knapsack_cover(n);
        for opts in [
            options::Options::new().with_seed(7),
            options::Options::new()
                .with_seed(7)
                .with_execution(exec::Execution::Dedicated(
                    exec::WorkerCount::new(2).unwrap(),
                )),
        ] {
            let (_, events) = record_trace(&built, &opts);
            let stamps: Vec<u64> = events.iter().filter_map(work_stamp).collect();
            assert!(!stamps.is_empty(), "n={n}");
            assert!(
                stamps.windows(2).all(|w| w.first() <= w.get(1)),
                "n={n}: {stamps:?}"
            );
            epochs_seen += events
                .iter()
                .filter(|ev| {
                    matches!(ev, outcome::ProgressEvent::EpochCommitted { work_units, .. } if *work_units > 0)
                })
                .count();
        }
    }
    assert!(epochs_seen > 0);
}

#[test]
fn single_thread_and_multi_thread_thread_pool_produce_bit_exact_repeats() {
    let built = build_multi_knapsack_cover(16);

    // 1. Sequential determinism & observer invariance
    let seq_opts = options::Options::new()
        .with_emphasis(options::Emphasis::Thorough)
        .with_seed(123_456);
    let baseline = built.solve(&seq_opts).unwrap();
    check::check_outcome(&built, &baseline).unwrap();
    let (obs_out_1, events_1) = record_trace(&built, &seq_opts);
    let (obs_out_2, events_2) = record_trace(&built, &seq_opts);

    assert_eq!(baseline.objective(), obs_out_1.objective());
    assert_eq!(baseline.stats(), obs_out_1.stats());
    assert_eq!(obs_out_1.solution(), obs_out_2.solution());
    assert_eq!(obs_out_1.stats(), obs_out_2.stats());
    assert_eq!(events_1, events_2);

    // 2. Parallel Workers(4) bit-exact determinism
    let par_opts = options::Options::new()
        .with_emphasis(options::Emphasis::Thorough)
        .with_execution(exec::Execution::Dedicated(
            exec::WorkerCount::new(4).unwrap(),
        ))
        .with_seed(987_654);
    let (par_1, par_ev_1) = record_trace(&built, &par_opts);
    let (par_2, par_ev_2) = record_trace(&built, &par_opts);
    check::check_outcome(&built, &par_1).unwrap();
    assert_eq!(par_1.objective(), baseline.objective());
    assert_eq!(par_1.solution(), par_2.solution());
    assert_eq!(par_1.stats(), par_2.stats());
    assert_eq!(par_ev_1, par_ev_2);

    // 3. Shared ThreadPool across repeated sequential solves (bit-exact reuse) AND concurrent
    //    threads running independent pools + confirming concurrent same-pool contention never
    //    poisons subsequent solves on that ThreadPool.
    let w4 = exec::WorkerCount::new(4).unwrap();
    let cfg = exec::ThreadPoolConfig::new(w4).with_name_prefix("milp-det");
    let pool = exec::ThreadPool::with_config(cfg).unwrap();
    let pool_opts = options::Options::new()
        .with_emphasis(options::Emphasis::Thorough)
        .with_execution(exec::Execution::Pool {
            pool: pool.clone(),
            workers: w4,
        })
        .with_seed(555);
    let pool_ref = built.solve(&pool_opts).unwrap();
    check::check_outcome(&built, &pool_ref).unwrap();

    for _ in 0..3 {
        let (out, ev) = record_trace(&built, &pool_opts);
        assert_eq!(out.objective(), pool_ref.objective());
        assert_eq!(out.solution(), pool_ref.solution());
        assert_eq!(out.stats(), pool_ref.stats());
        let (_, expected_ev) = record_trace(&built, &pool_opts);
        assert_eq!(ev, expected_ev);
    }

    // Concurrent solves with separate per-thread ThreadPools stay isolated and bit-identical.
    let handles: Vec<_> = (0..3)
        .map(|idx| {
            let b_clone = built.clone();
            thread::spawn(move || {
                let w2 = exec::WorkerCount::new(2).unwrap();
                let t_cfg =
                    exec::ThreadPoolConfig::new(w2).with_name_prefix(format!("milp-t{idx}"));
                let t_pool = exec::ThreadPool::with_config(t_cfg).unwrap();
                let t_opts = options::Options::new()
                    .with_emphasis(options::Emphasis::Thorough)
                    .with_execution(exec::Execution::Pool {
                        pool: t_pool,
                        workers: w2,
                    })
                    .with_seed(555);
                record_trace(&b_clone, &t_opts)
            })
        })
        .collect();

    let (ref_t_out, ref_t_ev) = {
        let w2 = exec::WorkerCount::new(2).unwrap();
        let t_pool = exec::ThreadPool::new(w2).unwrap();
        let t_opts = options::Options::new()
            .with_emphasis(options::Emphasis::Thorough)
            .with_execution(exec::Execution::Pool {
                pool: t_pool,
                workers: w2,
            })
            .with_seed(555);
        record_trace(&built, &t_opts)
    };
    for h in handles {
        let (out, ev) = h.join().unwrap();
        assert_eq!(out.objective(), ref_t_out.objective());
        assert_eq!(out.solution(), ref_t_out.solution());
        assert_eq!(out.stats(), ref_t_out.stats());
        assert_eq!(ev, ref_t_ev);
    }

    // Concurrent same-pool solves return Ok or clean DuplicateSolve without poisoning `pool`.
    let race_handles: Vec<_> = (0..2)
        .map(|_| {
            let b_clone = built.clone();
            let o_clone = pool_opts.clone();
            thread::spawn(move || b_clone.solve(&o_clone))
        })
        .collect();
    for h in race_handles {
        match h.join().unwrap() {
            Ok(out) => assert_eq!(out.objective(), pool_ref.objective()),
            Err(outcome::SolveError::Execution(exec::ExecError::DuplicateSolve)) => {}
            Err(other) => panic!("unexpected shared-pool concurrent error: {other}"),
        }
    }
    let after_race = built.solve(&pool_opts).unwrap();
    assert_eq!(after_race.solution(), pool_ref.solution());
    assert_eq!(after_race.stats(), pool_ref.stats());
}

#[test]
fn prefix_determinism_holds_for_budget_l_vs_2l_sequential_parallel_and_lazy() {
    // 1. Lazy callback prefix determinism (`L` vs `2*L`)
    let mut lazy_m = model::Model::new();
    let x = lazy_m.bin_var().unwrap();
    let y = lazy_m.bin_var().unwrap();
    lazy_m.lazy_callback(PairCapCut { vars: [x, y] }).unwrap();
    lazy_m.maximize(3 * x + 2 * y).unwrap();
    let lazy_built = lazy_m.build().unwrap();
    let lazy_full = lazy_built.solve(&options::Options::default()).unwrap();
    assert!(lazy_full.is_optimal());

    let solved_work = lazy_full.stats().work_units.max(1_000_000);
    let opts_lazy_a = options::Options::new().with_limits(options::Limits::work(
        options::WorkUnits::new(solved_work).unwrap(),
    ));
    let opts_lazy_b = options::Options::new().with_limits(options::Limits::work(
        options::WorkUnits::new(solved_work * 2).unwrap(),
    ));
    let (la1, ev_la1) = record_trace(&lazy_built, &opts_lazy_a);
    let (la2, ev_la2) = record_trace(&lazy_built, &opts_lazy_a);
    let (lb, ev_lb) = record_trace(&lazy_built, &opts_lazy_b);
    assert_eq!(la1.stats(), la2.stats());
    assert_eq!(ev_la1, ev_la2);
    assert_eq!(non_terminal_prefix(&ev_la1), non_terminal_prefix(&ev_lb));
    assert_eq!(la1.objective(), lb.objective());

    // 2. Non-trivial MILP prefix check at tight budget L vs 2*L under sequential & workers(2)
    let built = build_multi_knapsack_cover(20);
    let wu_l = milp::work_units!(200);
    let wu_2l = milp::work_units!(400);

    for par in [
        exec::Execution::Inline,
        exec::Execution::Dedicated(exec::WorkerCount::new(2).unwrap()),
    ] {
        let o_l = options::Options::new()
            .with_emphasis(options::Emphasis::SearchOnly)
            .with_execution(par.clone())
            .with_limits(options::Limits::work(wu_l));
        let o_2l = options::Options::new()
            .with_emphasis(options::Emphasis::SearchOnly)
            .with_execution(par)
            .with_limits(options::Limits::work(wu_2l));

        let (res_l1, trace_l1) = record_trace(&built, &o_l);
        let (res_l2, trace_l2) = record_trace(&built, &o_l);
        let (res_2l, trace_2l) = record_trace(&built, &o_2l);

        support::assert_outcome_valid("prefix_L1", &built, &res_l1);
        support::assert_outcome_valid("prefix_2L", &built, &res_2l);
        assert_eq!(res_l1.stats(), res_l2.stats());
        assert_eq!(trace_l1, trace_l2);

        let p_l = non_terminal_prefix(&trace_l1);
        let p_2l = non_terminal_prefix(&trace_2l);
        assert!(
            p_2l.starts_with(&p_l),
            "2*L execution trace did not extend L prefix deterministically:\nL={p_l:?}\n2L={p_2l:?}"
        );
        assert!(res_l1.stats().work_units <= res_2l.stats().work_units);
    }

    let _ = exact::Rational::ZERO;
}

#[derive(Clone, Copy)]
enum FixedIntColumn {
    Absent,
    Present,
}

fn build_wide_lp(fixed_int: FixedIntColumn) -> model::BuiltModel {
    let mut m = model::Model::new();
    if matches!(fixed_int, FixedIntColumn::Present) {
        let _ = m.int_var(1..=1).unwrap();
    }
    let vars: Vec<model::Var> = (0..120).map(|_| m.real_var(0.0..=10.0).unwrap()).collect();
    for r in 0..80 {
        let row: model::LinearExpr = vars
            .iter()
            .enumerate()
            .filter(|(j, _)| (j + r) % 7 == 0)
            .map(|(j, &v)| (v, i64::try_from(1 + (j * 3 + r * 5) % 11).unwrap()))
            .collect();
        m.constrain(row.le(40)).unwrap();
    }
    let obj: model::LinearExpr = vars
        .iter()
        .enumerate()
        .map(|(j, &v)| (v, i64::try_from(2 + (j * 5) % 13).unwrap()))
        .collect();
    m.maximize(obj).unwrap();
    m.build().unwrap()
}

#[test]
fn pure_lp_and_fixed_mip_preserve_l_vs_2l_prefix_determinism() {
    for (label, fixed_int, budget_l) in [
        ("pure_lp", FixedIntColumn::Absent, 3_703_u64),
        ("fixed_mip_pure_lp", FixedIntColumn::Present, 1_300_u64),
    ] {
        let built = build_wide_lp(fixed_int);
        let o_l = options::Options::new().with_limits(options::Limits::work(
            options::WorkUnits::new(budget_l).unwrap(),
        ));
        let o_2l = options::Options::new().with_limits(options::Limits::work(
            options::WorkUnits::new(budget_l * 2).unwrap(),
        ));
        let o_unlim = options::Options::new();

        let (res_l, ev_l) = record_trace(&built, &o_l);
        let (res_2l, ev_2l) = record_trace(&built, &o_2l);
        let (res_u, ev_u) = record_trace(&built, &o_unlim);
        support::assert_outcome_valid(label, &built, &res_l);
        support::assert_outcome_valid(label, &built, &res_2l);
        support::assert_outcome_valid(label, &built, &res_u);

        let p_l = non_terminal_prefix(&ev_l);
        let p_2l = non_terminal_prefix(&ev_2l);
        let p_u = non_terminal_prefix(&ev_u);
        assert!(
            p_2l.starts_with(&p_l),
            "{label}: 2*L did not extend L prefix:\nL={p_l:?}\n2L={p_2l:?}"
        );
        assert!(
            p_u.starts_with(&p_2l),
            "{label}: Unlimited did not extend 2*L prefix:\n2L={p_2l:?}\nU={p_u:?}"
        );
    }
}

#[test]
fn multi_block_mip_unlimited_and_large_finite_work_match_non_terminal_prefix() {
    let mut m = model::Model::new();
    let mut obj = model::LinearExpr::zero();
    for b in 0..2_usize {
        let xs: Vec<model::Var> = (0..10).map(|_| m.bin_var().unwrap()).collect();
        let row: model::LinearExpr = xs
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(3 + (i * 5 + b) % 11).unwrap()))
            .collect();
        m.constrain(row.le(25)).unwrap();
        for (i, &v) in xs.iter().enumerate() {
            obj += i64::try_from(4 + (i * 7 + b) % 13).unwrap() * v;
        }
    }
    m.maximize(obj).unwrap();
    let built = m.build().unwrap();

    let (out_u, ev_u) = record_trace(&built, &options::Options::new());
    let (out_b, ev_b) = record_trace(
        &built,
        &options::Options::new().with_limits(options::Limits::work(milp::work_units!(1_000_000))),
    );
    assert!(out_u.is_optimal());
    assert!(out_b.is_optimal());
    assert_eq!(non_terminal_prefix(&ev_u), non_terminal_prefix(&ev_b));
}
