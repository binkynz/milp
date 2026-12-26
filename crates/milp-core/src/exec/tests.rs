//! Unit tests for caller-owned execution pool, panic isolation, drain guarantees, and
//! [`exec::EpochExecutor`].

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use crate::exec::EpochExecutor as _;
use crate::{clock, exec};

#[test]
fn worker_count_and_config_validation() {
    assert!(exec::WorkerCount::new(0).is_err());
    assert!(exec::WorkerCount::new(1_025).is_err());
    assert_eq!(exec::WorkerCount::new(1).unwrap(), exec::WorkerCount::ONE);
    assert_eq!(exec::WorkerCount::new(1_024).unwrap().get(), 1_024);

    let bad_prefix = exec::ThreadPoolConfig::new(exec::WorkerCount::new(2).unwrap())
        .with_name_prefix("bad\0prefix");
    assert!(matches!(
        exec::ThreadPool::new(bad_prefix),
        Err(exec::ExecError::InvalidNamePrefix)
    ));

    let bad_stack =
        exec::ThreadPoolConfig::new(exec::WorkerCount::new(2).unwrap()).with_stack_size(0);
    assert!(matches!(
        exec::ThreadPool::new(bad_stack),
        Err(exec::ExecError::InvalidStackSize)
    ));
}

#[test]
fn inline_dedicated_and_epoch_executor_trait_work_and_isolate_panics() {
    let exec_inline = exec::Execution::Inline;
    assert_eq!(exec_inline.worker_count(), exec::WorkerCount::ONE);
    let out = exec_inline
        .run_epoch(exec::SolveId::new(1), None, |w| w.get() + 10)
        .unwrap();
    assert_eq!(out, vec![10]);

    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let cancelled = exec_inline.execute_epoch(exec::SolveId::new(2), Some(&cancel), |_| 1_u32);
    assert!(matches!(cancelled, Err(exec::ExecError::Cancelled { .. })));

    let exec_ded = exec::Execution::Dedicated(exec::WorkerCount::new(3).unwrap());
    let out_ded = exec_ded
        .run_epoch(exec::SolveId::new(3), None, |w| u32::from(w.get()) * 2)
        .unwrap();
    assert_eq!(out_ded, vec![0, 2, 4]);

    let panic_ded = exec_ded.execute_epoch(exec::SolveId::new(4), None, |w| {
        if w == clock::WorkerId::new(2) {
            panic!("boom");
        }
        w.get()
    });
    assert!(matches!(
        panic_ded,
        Err(exec::ExecError::WorkerPanicked { worker, .. }) if worker == clock::WorkerId::new(2)
    ));
}

#[test]
fn stress_eight_concurrent_solves_on_two_thread_pool_with_three_workers() {
    let pool = exec::ThreadPool::new(
        exec::ThreadPoolConfig::new(exec::WorkerCount::new(2).unwrap())
            .with_name_prefix("stress")
            .with_stack_size(1024 * 1024),
    )
    .unwrap();
    assert_eq!(pool.thread_count(), 2);

    let start_barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();

    for idx in 0..8_u64 {
        let p = pool.clone();
        let sb = Arc::clone(&start_barrier);
        handles.push(thread::spawn(move || {
            let solve = p.next_solve_id();
            let exec = exec::Execution::Pool {
                pool: p,
                workers: exec::WorkerCount::new(3).unwrap(),
            };
            sb.wait();
            let mut sum = 0_u64;
            for epoch in 0..4_u64 {
                let shared = Arc::new(AtomicUsize::new(0));
                let shared_task = Arc::clone(&shared);
                let res = exec
                    .execute_epoch(solve, None, move |w| {
                        shared_task.fetch_add(1, Ordering::Relaxed);
                        (idx + 1) * 100 + epoch * 10 + u64::from(w.get())
                    })
                    .unwrap();
                assert_eq!(res.len(), 3);
                assert_eq!(Arc::try_unwrap(shared).unwrap().into_inner(), 3);
                sum += res.into_iter().sum::<u64>();
            }
            sum
        }));
    }

    for (idx, h) in handles.into_iter().enumerate() {
        let total = h.join().unwrap();
        let idx_u64 = u64::try_from(idx).unwrap();
        let expected: u64 = (0..4_u64)
            .map(|e| {
                (0..3_u64)
                    .map(|w| (idx_u64 + 1) * 100 + e * 10 + w)
                    .sum::<u64>()
            })
            .sum();
        assert_eq!(total, expected);
    }
}

#[test]
fn worker_panic_isolates_only_its_solve_and_drains_inflight_workers() {
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(
        exec::WorkerCount::new(2).unwrap(),
    ))
    .unwrap();
    let workers = exec::WorkerCount::new(3).unwrap();

    let in_flight_done = Arc::new(AtomicBool::new(false));
    let entered_w1 = Arc::new(Barrier::new(2));
    let release_w1 = Arc::new(Barrier::new(2));

    let p_bad = pool.clone();
    let flag = Arc::clone(&in_flight_done);
    let e1 = Arc::clone(&entered_w1);
    let r1 = Arc::clone(&release_w1);

    let bad_handle = thread::spawn(move || {
        p_bad.execute_epoch(exec::SolveId::new(100), workers, None, move |w| {
            if w == clock::WorkerId::new(1) {
                e1.wait();
                r1.wait();
                flag.store(true, Ordering::Release);
                1_u32
            } else if w == clock::WorkerId::new(2) {
                panic!("deliberate worker panic");
            } else {
                0_u32
            }
        })
    });

    entered_w1.wait();
    release_w1.wait();

    let bad_result = bad_handle.join().unwrap();
    assert!(matches!(
        bad_result,
        Err(exec::ExecError::WorkerPanicked { solve, .. }) if solve == exec::SolveId::new(100)
    ));
    assert!(in_flight_done.load(Ordering::Acquire));

    let ok_res = pool
        .execute_epoch(exec::SolveId::new(101), workers, None, |w| w.get() + 1)
        .unwrap();
    assert_eq!(ok_res, vec![1, 2, 3]);
}

#[test]
fn cancel_token_aborts_unclaimed_tasks_and_drains_inflight_tasks() {
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(
        exec::WorkerCount::new(2).unwrap(),
    ))
    .unwrap();
    let cancel = clock::CancelToken::new();
    let entered = Arc::new(AtomicUsize::new(0));
    let completed = Arc::new(AtomicUsize::new(0));

    let c_task = cancel.clone();
    let e_task = Arc::clone(&entered);
    let d_task = Arc::clone(&completed);

    let res = pool.execute_epoch(
        exec::SolveId::new(200),
        exec::WorkerCount::new(4).unwrap(),
        Some(&cancel),
        move |w| {
            e_task.fetch_add(1, Ordering::AcqRel);
            if w == clock::WorkerId::MAIN {
                c_task.cancel();
            }
            d_task.fetch_add(1, Ordering::AcqRel);
            w.get()
        },
    );

    assert!(
        res.is_ok()
            || matches!(res, Err(exec::ExecError::Cancelled { solve }) if solve == exec::SolveId::new(200))
    );
    assert_eq!(
        entered.load(Ordering::Acquire),
        completed.load(Ordering::Acquire)
    );
}

fn count(workers: u16) -> exec::WorkerCount {
    exec::WorkerCount::new(workers).unwrap()
}

fn pool_execution(threads: u16, workers: u16) -> exec::Execution {
    exec::Execution::Pool {
        pool: exec::ThreadPool::new(exec::ThreadPoolConfig::new(count(threads))).unwrap(),
        workers: count(workers),
    }
}

#[test]
fn sub_executor_caps_workers_and_keeps_the_mode_outside_workers() {
    let inline = exec::Execution::Inline.sub_executor(count(8));
    assert!(matches!(inline, exec::Execution::Inline));

    let dedicated = exec::Execution::Dedicated(count(4));
    assert!(matches!(
        dedicated.sub_executor(count(3)),
        exec::Execution::Dedicated(workers) if workers == count(3)
    ));

    let pooled = pool_execution(2, 4);
    assert_eq!(pooled.sub_executor(count(16)).workers(), count(4));
    let capped = pooled.sub_executor(count(2));
    assert!(matches!(
        capped,
        exec::Execution::Pool { workers, .. } if workers == count(2)
    ));
    assert_eq!(
        capped
            .execute_epoch(exec::SolveId::new(1), None, clock::WorkerId::get)
            .unwrap(),
        vec![0, 1]
    );

    for execution in [dedicated, pooled] {
        let single = execution.sub_executor(exec::WorkerCount::ONE);
        assert!(matches!(single, exec::Execution::Inline));
    }
}

#[test]
fn sub_executor_is_inline_in_every_worker_and_nested_epochs_complete() {
    // More logical workers than threads, so the caller also helps with queued tasks.
    for execution in [
        pool_execution(1, 6),
        pool_execution(2, 6),
        exec::Execution::Dedicated(count(6)),
    ] {
        let outer = execution.clone();
        let nested = execution
            .execute_epoch(exec::SolveId::new(1), None, move |worker| {
                let inner = outer.sub_executor(count(6));
                // Reuses the active outer identifier, which only an inline epoch accepts.
                let ran = inner.execute_epoch(exec::SolveId::new(1), None, move |_| worker.get());
                (matches!(inner, exec::Execution::Inline), ran)
            })
            .unwrap();
        let expected: Vec<_> = (0..6_u16).map(|w| (true, Ok(vec![w]))).collect();
        assert_eq!(nested, expected);

        // The caller thread leaves worker scope with the epoch.
        assert_eq!(execution.sub_executor(count(6)).workers(), count(6));
    }
}

#[test]
fn worker_scope_is_left_after_a_task_panics() {
    for execution in [pool_execution(1, 3), exec::Execution::Dedicated(count(3))] {
        let failed = execution.execute_epoch(exec::SolveId::new(1), None, |worker| {
            if worker == clock::WorkerId::MAIN {
                panic!("deliberate main panic");
            }
        });
        assert!(matches!(
            failed,
            Err(exec::ExecError::WorkerPanicked { .. })
        ));
        assert_eq!(execution.sub_executor(count(3)).workers(), count(3));
    }
}

#[test]
fn next_solve_id_is_monotonic_and_clear_of_caller_chosen_ids() {
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(count(1))).unwrap();
    let first = pool.next_solve_id();
    assert!(first.get() > u64::from(u32::MAX));
    let shared = pool.clone();
    assert!(shared.next_solve_id() > first);
    assert!(pool.next_solve_id().get() > first.get() + 1);

    // Allocated phases run while an epoch under a fixed identifier is still active.
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let (task_entered, task_release) = (Arc::clone(&entered), Arc::clone(&release));
    let fixed_pool = pool.clone();
    let fixed = thread::spawn(move || {
        fixed_pool.execute_epoch(exec::SolveId::new(1), count(2), None, move |worker| {
            if worker == clock::WorkerId::MAIN {
                task_entered.wait();
                task_release.wait();
            }
        })
    });
    entered.wait();
    let results: Vec<_> = (0..4)
        .map(|_| pool.execute_epoch(pool.next_solve_id(), count(2), None, |w| w.get()))
        .collect();
    release.wait();
    assert!(fixed.join().unwrap().is_ok());
    assert!(results.into_iter().all(|ran| ran == Ok(vec![0, 1])));
}

#[test]
fn cancelled_epoch_releases_every_task_before_returning() {
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(count(4))).unwrap();
    for _ in 0..4_000 {
        let cancel = clock::CancelToken::new();
        let signal = cancel.clone();
        let owned = Arc::new(());
        let held = Arc::clone(&owned);
        // The main worker cancels mid-epoch, so pool threads claim and abort queued tasks.
        let _ = pool.execute_epoch(pool.next_solve_id(), count(16), Some(&cancel), move |_| {
            signal.cancel();
            Arc::strong_count(&held)
        });
        assert_eq!(Arc::strong_count(&owned), 1);
    }
}

#[test]
fn execution_allocates_solve_ids_only_where_a_pool_is_shared() {
    let pooled = pool_execution(1, 2);
    let first = pooled.next_solve_id();
    assert!(first.get() > u64::from(u32::MAX));
    assert!(pooled.clone().next_solve_id() > first);

    for unshared in [
        exec::Execution::Inline,
        exec::Execution::Dedicated(count(3)),
    ] {
        assert_eq!(unshared.next_solve_id(), exec::SolveId::new(0));
        assert_eq!(unshared.next_solve_id(), exec::SolveId::new(0));
    }
}

#[test]
fn both_epoch_modes_collect_in_worker_order_and_name_the_panicking_worker() {
    for execution in [pool_execution(2, 4), exec::Execution::Dedicated(count(4))] {
        let ran = execution.execute_epoch(execution.next_solve_id(), None, |w| w.get() * 10);
        assert_eq!(ran, Ok(vec![0, 10, 20, 30]));

        for culprit in 0..4 {
            let solve = execution.next_solve_id();
            let failed = execution.execute_epoch(solve, None, move |w| {
                assert!(w.get() != culprit, "deliberate panic");
            });
            assert_eq!(
                failed,
                Err(exec::ExecError::WorkerPanicked {
                    solve,
                    worker: clock::WorkerId::new(culprit),
                })
            );
        }
    }
}
