//! Unit tests for `ThreadPool` reference lifetime and cancellation-hook isolation.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;

use super::{ThreadPool, run_dedicated};
use crate::clock::CancelToken;
use crate::coord::WorkerId;
use crate::exec::{Error, SolveId, ThreadPoolConfig, WorkerCount};
use crate::util;

fn signal_flag(pair: &(Mutex<bool>, Condvar)) {
    let mut guard = util::lock_unpoisoned(&pair.0);
    *guard = true;
    pair.1.notify_all();
}

fn wait_flag(pair: &(Mutex<bool>, Condvar)) {
    let mut guard = util::lock_unpoisoned(&pair.0);
    while !*guard {
        guard = pair.1.wait(guard).unwrap_or_else(PoisonError::into_inner);
    }
}

#[test]
fn execute_epoch_does_not_leak_pool_shared_refs() {
    let pool = ThreadPool::new(&ThreadPoolConfig::new(WorkerCount::new(2).unwrap())).unwrap();
    let workers = WorkerCount::new(4).unwrap();
    let baseline = Arc::strong_count(&pool.inner.shared);

    for _ in 0..32 {
        let out = pool
            .execute_epoch(pool.next_solve_id(), workers, None, WorkerId::get)
            .unwrap();
        assert_eq!(out, vec![0, 1, 2, 3]);
    }

    let cancelled = CancelToken::new();
    cancelled.cancel();
    let err = pool.execute_epoch(
        pool.next_solve_id(),
        workers,
        Some(&cancelled),
        WorkerId::get,
    );
    assert!(matches!(err, Err(Error::Cancelled { .. })));

    let panicked = pool.execute_epoch(pool.next_solve_id(), workers, None, |w| -> u16 {
        assert_ne!(w.get(), 1, "expected worker panic");
        w.get()
    });
    assert!(matches!(panicked, Err(Error::WorkerPanicked { .. })));

    assert_eq!(Arc::strong_count(&pool.inner.shared), baseline);
}

#[test]
fn cancel_hook_panic_on_pool_worker_keeps_pool_alive() {
    let pool = ThreadPool::new(&ThreadPoolConfig::new(WorkerCount::new(2).unwrap())).unwrap();
    let workers = WorkerCount::new(2).unwrap();
    let caller_id = thread::current().id();
    let fired = Arc::new((Mutex::new(false), Condvar::new()));
    let hook_fired = Arc::clone(&fired);

    let cancel = CancelToken::with_hook(move || {
        if thread::current().id() != caller_id {
            signal_flag(&hook_fired);
            panic!("cancel hook boom on pool worker");
        }
        false
    });

    let task_fired = Arc::clone(&fired);
    let solve = pool.next_solve_id();
    let err = pool.execute_epoch(solve, workers, Some(&cancel), move |worker| {
        if worker == WorkerId::MAIN {
            wait_flag(&task_fired);
        }
        worker.get()
    });
    assert_eq!(
        err,
        Err(Error::WorkerPanicked {
            solve,
            worker: WorkerId::new(1),
        })
    );

    let recovered = pool
        .execute_epoch(pool.next_solve_id(), workers, None, WorkerId::get)
        .unwrap();
    assert_eq!(recovered, vec![0, 1]);
}

#[test]
fn cancel_hook_panic_on_main_worker_is_isolated() {
    let pool = ThreadPool::new(&ThreadPoolConfig::new(WorkerCount::new(1).unwrap())).unwrap();
    let workers = WorkerCount::new(2).unwrap();
    let caller_id = thread::current().id();

    let cancel = CancelToken::with_hook(move || {
        assert_ne!(
            thread::current().id(),
            caller_id,
            "cancel hook boom on main"
        );
        false
    });

    let solve = pool.next_solve_id();
    let err = pool.execute_epoch(solve, workers, Some(&cancel), WorkerId::get);
    assert_eq!(
        err,
        Err(Error::WorkerPanicked {
            solve,
            worker: WorkerId::MAIN,
        })
    );

    let recovered = pool
        .execute_epoch(pool.next_solve_id(), workers, None, WorkerId::get)
        .unwrap();
    assert_eq!(recovered, vec![0, 1]);
}

#[test]
fn cancel_hook_panic_in_await_barrier_is_isolated() {
    let pool = ThreadPool::new(&ThreadPoolConfig::new(WorkerCount::new(1).unwrap())).unwrap();
    let workers = WorkerCount::new(3).unwrap();
    let caller_id = thread::current().id();
    let caller_calls = AtomicUsize::new(0);
    let worker1_started = Arc::new((Mutex::new(false), Condvar::new()));
    let panic_fired = Arc::new((Mutex::new(false), Condvar::new()));
    let hook_fired = Arc::clone(&panic_fired);

    let cancel = CancelToken::with_hook(move || {
        if thread::current().id() == caller_id && caller_calls.fetch_add(1, Ordering::AcqRel) == 1 {
            signal_flag(&hook_fired);
            panic!("cancel hook boom in await_barrier");
        }
        false
    });

    let task_started = Arc::clone(&worker1_started);
    let task_fired = Arc::clone(&panic_fired);
    let solve = pool.next_solve_id();
    let err = pool.execute_epoch(solve, workers, Some(&cancel), move |worker| {
        if worker == WorkerId::MAIN {
            wait_flag(&task_started);
        } else if worker == WorkerId::new(1) {
            signal_flag(&task_started);
            wait_flag(&task_fired);
        }
        worker.get()
    });
    assert_eq!(
        err,
        Err(Error::WorkerPanicked {
            solve,
            worker: WorkerId::new(2),
        })
    );

    let recovered = pool
        .execute_epoch(pool.next_solve_id(), workers, None, WorkerId::get)
        .unwrap();
    assert_eq!(recovered, vec![0, 1, 2]);
}

#[test]
fn reentrant_cancel_hook_does_not_deadlock() {
    let pool = ThreadPool::new(&ThreadPoolConfig::new(WorkerCount::new(2).unwrap())).unwrap();
    let workers = WorkerCount::new(2).unwrap();
    let caller_id = thread::current().id();
    let entered = AtomicBool::new(false);
    let hook_done = Arc::new((Mutex::new(false), Condvar::new()));
    let hook_signal = Arc::clone(&hook_done);
    let inner_pool = pool.clone();

    let cancel = CancelToken::with_hook(move || {
        if thread::current().id() != caller_id && !entered.swap(true, Ordering::AcqRel) {
            let nested = inner_pool
                .execute_epoch(inner_pool.next_solve_id(), workers, None, WorkerId::get)
                .unwrap();
            assert_eq!(nested, vec![0, 1]);
            signal_flag(&hook_signal);
        }
        false
    });

    let task_wait = Arc::clone(&hook_done);
    let out = pool
        .execute_epoch(pool.next_solve_id(), workers, Some(&cancel), move |w| {
            if w == WorkerId::MAIN {
                wait_flag(&task_wait);
            }
            w.get()
        })
        .unwrap();
    assert_eq!(out, vec![0, 1]);
}

#[test]
fn cancel_hook_panic_in_run_dedicated_returns_error() {
    let workers = WorkerCount::new(3).unwrap();
    let caller_id = thread::current().id();
    let fired = Arc::new((Mutex::new(false), Condvar::new()));
    let hook_fired = Arc::clone(&fired);

    let cancel = CancelToken::with_hook(move || {
        if thread::current().id() != caller_id {
            signal_flag(&hook_fired);
            panic!("cancel hook boom in run_dedicated");
        }
        false
    });

    let solve = SolveId::new(42);
    let err = run_dedicated(solve, workers, Some(&cancel), &|worker| {
        if worker == WorkerId::MAIN {
            wait_flag(&fired);
        }
        worker.get()
    });
    assert!(matches!(err, Err(Error::WorkerPanicked { solve: s, .. }) if s == solve));
}
