//! Bounded caller-owned execution thread pool and solve-partitioned epoch barrier scheduling.
//!
//! Provides [`Execution`] modes (`Inline`, `Dedicated`, and `Pool`), a cloneable [`ThreadPool`]
//! backed by persistent `std::thread` workers, and [`ThreadPool::execute_epoch`] with
//! [`SolveId`]-partitioned fair round-robin task queues. Inside an epoch, [`clock::WorkerId::MAIN`]
//! executes inline and performs barrier work-helping strictly on unclaimed tasks of its own
//! [`SolveId`]. Every task runs inside `std::panic::catch_unwind`, isolating panics to that solve's
//! barrier while keeping OS pool threads alive and ensuring full in-flight drain before return.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;

use thiserror::Error;

use crate::clock;

/// Checked logical/physical worker count bounded to `1..=1024`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkerCount(u16);

impl WorkerCount {
    /// Minimum permitted worker count (`1`).
    pub const MIN: u16 = 1;

    /// Maximum permitted worker count (`1024`).
    pub const MAX: u16 = 1_024;

    /// Single-worker inline count (`1`).
    pub const ONE: WorkerCount = WorkerCount(1);

    /// Validates `count` in `WorkerCount::MIN..=WorkerCount::MAX`.
    pub const fn new(count: u16) -> Result<WorkerCount, ExecError> {
        if count < WorkerCount::MIN || count > WorkerCount::MAX {
            return Err(ExecError::InvalidWorkerCount {
                count,
                min: WorkerCount::MIN,
                max: WorkerCount::MAX,
            });
        }

        Ok(WorkerCount(count))
    }

    /// Returns the raw `u16` worker count.
    pub const fn get(self) -> u16 {
        self.0
    }

    /// Returns the worker count as `usize`.
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for WorkerCount {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Unique identifier partitioning concurrent solves sharing a [`ThreadPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SolveId(u64);

impl SolveId {
    /// Creates a solve identifier from a raw `u64`.
    pub const fn new(id: u64) -> SolveId {
        SolveId(id)
    }

    /// Returns the raw `u64` identifier.
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for SolveId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "solve#{}", self.0)
    }
}

/// Configuration for constructing a bounded [`ThreadPool`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreadPoolConfig {
    /// Number of persistent OS worker threads to spawn.
    pub threads: WorkerCount,
    /// Prefix used when naming OS pool threads (`"<prefix>-<index>"`).
    pub name_prefix: String,
    /// Optional per-thread OS stack size in bytes.
    pub stack_size: Option<usize>,
}

impl ThreadPoolConfig {
    /// Creates a pool configuration with `threads` OS threads and default naming and stack size.
    pub fn new(threads: WorkerCount) -> ThreadPoolConfig {
        ThreadPoolConfig {
            threads,
            name_prefix: String::from("milp-worker"),
            stack_size: None,
        }
    }

    /// Sets the OS thread name prefix.
    #[must_use]
    pub fn with_name_prefix(mut self, prefix: impl Into<String>) -> ThreadPoolConfig {
        self.name_prefix = prefix.into();
        self
    }

    /// Sets an explicit stack size in bytes for each OS pool thread.
    #[must_use]
    pub fn with_stack_size(mut self, bytes: usize) -> ThreadPoolConfig {
        self.stack_size = Some(bytes);
        self
    }
}

/// Errors returned during pool construction or epoch execution.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ExecError {
    /// Requested worker or thread count lay outside `min..=max`.
    #[error("worker count {count} is outside supported range {min}..={max}")]
    InvalidWorkerCount {
        /// Requested count.
        count: u16,
        /// Minimum allowed count.
        min: u16,
        /// Maximum allowed count.
        max: u16,
    },
    /// Thread name prefix contained an interior NUL byte.
    #[error("thread name prefix contains an interior NUL byte")]
    InvalidNamePrefix,
    /// Stack size was explicitly set to zero bytes.
    #[error("thread stack size must be non-zero")]
    InvalidStackSize,
    /// OS thread creation failed while building the pool.
    #[error("failed to spawn pool thread {index}: {reason}")]
    SpawnFailed {
        /// Zero-based thread index that failed to spawn.
        index: u16,
        /// Operating-system error message.
        reason: String,
    },
    /// Concurrent epoch was submitted with an already-active [`SolveId`].
    #[error("{solve} already has an active epoch")]
    DuplicateSolve {
        /// Colliding solve identifier.
        solve: SolveId,
    },
    /// Epoch was aborted by a worker panic; only the owning solve's barrier is poisoned.
    #[error("{solve} aborted due to panic in {worker}")]
    WorkerPanicked {
        /// Affected solve identifier.
        solve: SolveId,
        /// First logical worker observed panicking.
        worker: clock::WorkerId,
    },
    /// Epoch halted early because the solve's [`clock::CancelToken`] was signaled.
    #[error("{solve} cancelled")]
    Cancelled {
        /// Cancelled solve identifier.
        solve: SolveId,
    },
    /// Pool is shutting down and cannot accept new work.
    #[error("thread pool is shutting down")]
    PoolShutDown,
}

/// Execution policy determining how a solver dispatches logical workers per epoch.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Execution {
    /// Run single-threaded inline on the caller's thread with zero pool overhead.
    Inline,
    /// Spawn scoped dedicated OS threads for `workers - 1` helpers plus inline main worker.
    Dedicated(WorkerCount),
    /// Dispatch logical workers onto a caller-owned bounded [`ThreadPool`].
    Pool {
        /// Shared pool executing logical workers `1..workers`.
        pool: ThreadPool,
        /// Logical worker count per epoch (`WorkerId(0)` runs inline + helps at barrier).
        workers: WorkerCount,
    },
}

impl Execution {
    /// Returns the logical worker count configured by this execution mode.
    pub const fn workers(&self) -> WorkerCount {
        match self {
            Execution::Inline => WorkerCount::ONE,
            Execution::Dedicated(workers) | Execution::Pool { workers, .. } => *workers,
        }
    }

    /// Executes one synchronous epoch across `self.workers()` logical workers, waiting for all
    /// workers to drain before returning.
    pub fn execute_epoch<R, F>(
        &self,
        solve: SolveId,
        cancel: Option<&clock::CancelToken>,
        task: F,
    ) -> Result<Vec<R>, ExecError>
    where
        F: Fn(clock::WorkerId) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        match self {
            Execution::Inline => run_inline_only(solve, cancel, &task),
            Execution::Dedicated(workers) => run_dedicated(solve, *workers, cancel, &task),
            Execution::Pool { pool, workers } => pool.execute_epoch(solve, *workers, cancel, task),
        }
    }
}

/// Caller-owned bounded pool of persistent OS worker threads (`Clone` via `Arc`).
///
/// Dropping the last [`ThreadPool`] handle cleanly signals shutdown and joins every OS worker
/// thread before returning.
#[derive(Clone, Debug)]
pub struct ThreadPool {
    inner: Arc<PoolInner>,
}

impl ThreadPool {
    /// Spawns a bounded persistent thread pool according to `config`.
    pub fn new(config: ThreadPoolConfig) -> Result<ThreadPool, ExecError> {
        if config.name_prefix.contains('\0') {
            return Err(ExecError::InvalidNamePrefix);
        }
        if config.stack_size == Some(0) {
            return Err(ExecError::InvalidStackSize);
        }

        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                solves: BTreeMap::new(),
                rr_cursor: SolveId::new(0),
                shutdown: PoolShutdown::Running,
            }),
            work_available: Condvar::new(),
            next_solve: AtomicU64::new(1),
        });

        let mut inner = PoolInner {
            shared: Arc::clone(&shared),
            handles: Vec::with_capacity(config.threads.as_usize()),
        };

        for index in 0..config.threads.get() {
            let mut builder =
                thread::Builder::new().name(format!("{}-{index}", config.name_prefix));
            if let Some(stack_size) = config.stack_size {
                builder = builder.stack_size(stack_size);
            }
            let thread_shared = Arc::clone(&shared);
            let handle = builder
                .spawn(move || pool_worker_loop(thread_shared))
                .map_err(|err| ExecError::SpawnFailed {
                    index,
                    reason: err.to_string(),
                })?;
            inner.handles.push(handle);
        }

        Ok(ThreadPool {
            inner: Arc::new(inner),
        })
    }

    /// Returns the number of persistent OS threads owned by this pool.
    pub fn thread_count(&self) -> usize {
        self.inner.handles.len()
    }

    /// Allocates a fresh unique [`SolveId`] from this pool's monotonic counter.
    pub fn next_solve_id(&self) -> SolveId {
        let id = self.inner.shared.next_solve.fetch_add(1, Ordering::Relaxed);
        SolveId::new(id)
    }

    /// Runs one deterministic epoch for `solve` across `workers` logical workers.
    ///
    /// Logical worker `0` (`WorkerId::MAIN`) runs inline on the calling thread and then performs
    /// barrier work-helping on any unclaimed tasks belonging strictly to `solve`. Logical workers
    /// `1..workers` are scheduled across pool threads in fair round-robin order across active
    /// `SolveId`s. All queued and in-flight workers of `solve` drain completely before this
    /// function returns, even after cancellation or a worker panic.
    pub fn execute_epoch<R, F>(
        &self,
        solve: SolveId,
        workers: WorkerCount,
        cancel: Option<&clock::CancelToken>,
        task: F,
    ) -> Result<Vec<R>, ExecError>
    where
        F: Fn(clock::WorkerId) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        if workers == WorkerCount::ONE {
            return run_inline_only(solve, cancel, &task);
        }

        let num_workers = workers.as_usize();
        let results: Arc<Mutex<Vec<Option<R>>>> =
            Arc::new(Mutex::new((0..num_workers).map(|_| None).collect()));
        let task_arc: Arc<F> = Arc::new(task);
        let cancel_arc: Option<clock::CancelToken> = cancel.cloned();
        let barrier = Arc::new(Condvar::new());

        let mut tasks = VecDeque::with_capacity(num_workers.saturating_sub(1));
        for w in 1..workers.get() {
            let worker = clock::WorkerId::new(w);
            let task_ref = Arc::clone(&task_arc);
            let results_ref = Arc::clone(&results);
            let cancel_ref = cancel_arc.clone();
            tasks.push_back(QueuedTask {
                worker,
                cancel: cancel_ref,
                run: Box::new(move || {
                    let out = task_ref(worker);
                    let mut guard = lock_unpoisoned(&results_ref);
                    if let Some(slot) = guard.get_mut(worker.index()) {
                        *slot = Some(out);
                    }
                }),
            });
        }

        {
            let mut state = lock_unpoisoned(&self.inner.shared.state);
            if state.shutdown == PoolShutdown::ShuttingDown {
                return Err(ExecError::PoolShutDown);
            }
            if state.solves.contains_key(&solve) {
                return Err(ExecError::DuplicateSolve { solve });
            }
            state.solves.insert(
                solve,
                SolveQueue {
                    tasks,
                    in_flight: 0,
                    health: QueueHealth::Healthy,
                    panicked_worker: None,
                    barrier: Arc::clone(&barrier),
                },
            );
        }
        self.inner.shared.work_available.notify_all();

        let drain_guard = SolveDrainGuard {
            shared: Arc::clone(&self.inner.shared),
            solve,
        };

        // Run WorkerId(0) inline unless already cancelled or poisoned.
        let main_aborted = cancel.is_some_and(clock::CancelToken::is_cancelled) || {
            let state = lock_unpoisoned(&self.inner.shared.state);
            state
                .solves
                .get(&solve)
                .is_some_and(|queue| queue.health == QueueHealth::Poisoned)
        };
        if !main_aborted {
            let main_res = catch_unwind(AssertUnwindSafe(|| task_arc(clock::WorkerId::MAIN)));
            match main_res {
                Ok(out) => {
                    let mut guard = lock_unpoisoned(&results);
                    if let Some(slot) = guard.get_mut(clock::WorkerId::MAIN.index()) {
                        *slot = Some(out);
                    }
                }
                Err(_) => {
                    let mut state = lock_unpoisoned(&self.inner.shared.state);
                    if let Some(queue) = state.solves.get_mut(&solve) {
                        queue.health = QueueHealth::Poisoned;
                        queue.panicked_worker.get_or_insert(clock::WorkerId::MAIN);
                    }
                }
            }
        }

        // Barrier work-helping strictly on unclaimed tasks of `solve`, then full drain wait.
        let (panicked_worker, was_poisoned) = loop {
            let claimed = {
                let mut state = lock_unpoisoned(&self.inner.shared.state);
                let Some(queue) = state.solves.get_mut(&solve) else {
                    break (None, false);
                };
                if let Some(queued) = queue.tasks.pop_front() {
                    let skip = queue.health == QueueHealth::Poisoned
                        || cancel.is_some_and(clock::CancelToken::is_cancelled);
                    Some((queued, skip))
                } else if queue.in_flight > 0 {
                    let barrier_ref = Arc::clone(&queue.barrier);
                    let _waited = barrier_ref
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                    continue;
                } else {
                    let finished = state.solves.remove(&solve);
                    break finished.map_or((None, false), |q| {
                        (q.panicked_worker, q.health == QueueHealth::Poisoned)
                    });
                }
            };

            if let Some((queued, skip)) = claimed
                && !skip
            {
                let res = catch_unwind(AssertUnwindSafe(queued.run));
                if res.is_err() {
                    let mut state = lock_unpoisoned(&self.inner.shared.state);
                    if let Some(queue) = state.solves.get_mut(&solve) {
                        queue.health = QueueHealth::Poisoned;
                        queue.panicked_worker.get_or_insert(queued.worker);
                    }
                }
            }
        };

        std::mem::forget(drain_guard);

        if was_poisoned {
            return Err(ExecError::WorkerPanicked {
                solve,
                worker: panicked_worker.unwrap_or(clock::WorkerId::MAIN),
            });
        }

        let mut guard = lock_unpoisoned(&results);
        let collected: Option<Vec<R>> = guard.iter_mut().map(Option::take).collect();
        match collected {
            Some(values) => Ok(values),
            None => Err(ExecError::Cancelled { solve }),
        }
    }
}

struct PoolInner {
    shared: Arc<PoolShared>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl fmt::Debug for PoolInner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PoolInner")
            .field("threads", &self.handles.len())
            .finish()
    }
}

impl Drop for PoolInner {
    fn drop(&mut self) {
        {
            let mut state = lock_unpoisoned(&self.shared.state);
            state.shutdown = PoolShutdown::ShuttingDown;
        }
        self.shared.work_available.notify_all();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PoolShutdown {
    Running,
    ShuttingDown,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QueueHealth {
    Healthy,
    Poisoned,
}

struct PoolShared {
    state: Mutex<PoolState>,
    work_available: Condvar,
    next_solve: AtomicU64,
}

struct PoolState {
    solves: BTreeMap<SolveId, SolveQueue>,
    rr_cursor: SolveId,
    shutdown: PoolShutdown,
}

struct SolveQueue {
    tasks: VecDeque<QueuedTask>,
    in_flight: usize,
    health: QueueHealth,
    panicked_worker: Option<clock::WorkerId>,
    barrier: Arc<Condvar>,
}

struct QueuedTask {
    worker: clock::WorkerId,
    cancel: Option<clock::CancelToken>,
    run: Box<dyn FnOnce() + Send>,
}

struct SolveDrainGuard {
    shared: Arc<PoolShared>,
    solve: SolveId,
}

impl Drop for SolveDrainGuard {
    fn drop(&mut self) {
        let mut state = lock_unpoisoned(&self.shared.state);
        while let Some(queue) = state.solves.get_mut(&self.solve) {
            queue.health = QueueHealth::Poisoned;
            queue.tasks.clear();
            if queue.in_flight == 0 {
                state.solves.remove(&self.solve);
                break;
            }
            let barrier_ref = Arc::clone(&queue.barrier);
            state = barrier_ref
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn pick_fair_solve(state: &mut PoolState) -> Option<(SolveId, QueuedTask)> {
    let target = state
        .solves
        .range(state.rr_cursor..)
        .chain(state.solves.range(..state.rr_cursor))
        .find(|(_, queue)| !queue.tasks.is_empty())
        .map(|(&id, _)| id)?;

    let queue = state.solves.get_mut(&target)?;
    let task = queue.tasks.pop_front()?;
    queue.in_flight = queue.in_flight.saturating_add(1);
    state.rr_cursor = SolveId::new(target.get().wrapping_add(1));

    Some((target, task))
}

fn pool_worker_loop(shared: Arc<PoolShared>) {
    loop {
        let (solve, task, aborted) = {
            let mut state = lock_unpoisoned(&shared.state);
            loop {
                if let Some((solve, task)) = pick_fair_solve(&mut state) {
                    let aborted = state
                        .solves
                        .get(&solve)
                        .is_some_and(|queue| queue.health == QueueHealth::Poisoned)
                        || task
                            .cancel
                            .as_ref()
                            .is_some_and(clock::CancelToken::is_cancelled);
                    break (solve, task, aborted);
                }
                if state.shutdown == PoolShutdown::ShuttingDown {
                    return;
                }
                state = shared
                    .work_available
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        };

        let panicked = if aborted {
            false
        } else {
            catch_unwind(AssertUnwindSafe(task.run)).is_err()
        };

        {
            let mut state = lock_unpoisoned(&shared.state);
            if let Some(queue) = state.solves.get_mut(&solve) {
                queue.in_flight = queue.in_flight.saturating_sub(1);
                if panicked {
                    queue.health = QueueHealth::Poisoned;
                    queue.panicked_worker.get_or_insert(task.worker);
                }
                if queue.tasks.is_empty() && queue.in_flight == 0 {
                    queue.barrier.notify_all();
                }
            }
        }
    }
}

fn run_inline_only<R, F>(
    solve: SolveId,
    cancel: Option<&clock::CancelToken>,
    task: &F,
) -> Result<Vec<R>, ExecError>
where
    F: Fn(clock::WorkerId) -> R,
{
    if cancel.is_some_and(clock::CancelToken::is_cancelled) {
        return Err(ExecError::Cancelled { solve });
    }
    match catch_unwind(AssertUnwindSafe(|| task(clock::WorkerId::MAIN))) {
        Ok(value) => Ok(vec![value]),
        Err(_) => Err(ExecError::WorkerPanicked {
            solve,
            worker: clock::WorkerId::MAIN,
        }),
    }
}

fn run_dedicated<R, F>(
    solve: SolveId,
    workers: WorkerCount,
    cancel: Option<&clock::CancelToken>,
    task: &F,
) -> Result<Vec<R>, ExecError>
where
    F: Fn(clock::WorkerId) -> R + Send + Sync,
    R: Send,
{
    if workers == WorkerCount::ONE {
        return run_inline_only(solve, cancel, task);
    }

    let count = workers.as_usize();
    let results: Mutex<Vec<Option<R>>> = Mutex::new((0..count).map(|_| None).collect());
    let panicked: Mutex<Option<clock::WorkerId>> = Mutex::new(None);

    thread::scope(|scope| {
        for w in 1..workers.get() {
            let worker = clock::WorkerId::new(w);
            let results_ref = &results;
            let panicked_ref = &panicked;
            scope.spawn(move || {
                if cancel.is_some_and(clock::CancelToken::is_cancelled) {
                    return;
                }
                match catch_unwind(AssertUnwindSafe(|| task(worker))) {
                    Ok(value) => {
                        let mut guard = lock_unpoisoned(results_ref);
                        if let Some(slot) = guard.get_mut(worker.index()) {
                            *slot = Some(value);
                        }
                    }
                    Err(_) => {
                        let mut guard = lock_unpoisoned(panicked_ref);
                        guard.get_or_insert(worker);
                    }
                }
            });
        }

        if !cancel.is_some_and(clock::CancelToken::is_cancelled) {
            match catch_unwind(AssertUnwindSafe(|| task(clock::WorkerId::MAIN))) {
                Ok(value) => {
                    let mut guard = lock_unpoisoned(&results);
                    if let Some(slot) = guard.get_mut(clock::WorkerId::MAIN.index()) {
                        *slot = Some(value);
                    }
                }
                Err(_) => {
                    let mut guard = lock_unpoisoned(&panicked);
                    guard.get_or_insert(clock::WorkerId::MAIN);
                }
            }
        }
    });

    if let Some(worker) = *lock_unpoisoned(&panicked) {
        return Err(ExecError::WorkerPanicked { solve, worker });
    }

    let mut guard = lock_unpoisoned(&results);
    let collected: Option<Vec<R>> = guard.iter_mut().map(Option::take).collect();
    match collected {
        Some(values) => Ok(values),
        None => Err(ExecError::Cancelled { solve }),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;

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
    fn inline_and_dedicated_fast_paths_execute_and_isolate_panics() {
        let exec_inline = exec::Execution::Inline;
        assert_eq!(exec_inline.workers(), exec::WorkerCount::ONE);
        let out = exec_inline
            .execute_epoch(exec::SolveId::new(1), None, |w| w.get() + 10)
            .unwrap();
        assert_eq!(out, vec![10]);

        let cancel = clock::CancelToken::new();
        cancel.cancel();
        let cancelled = exec_inline.execute_epoch(exec::SolveId::new(2), Some(&cancel), |_| 1_u32);
        assert!(matches!(cancelled, Err(exec::ExecError::Cancelled { .. })));

        let exec_ded = exec::Execution::Dedicated(exec::WorkerCount::new(3).unwrap());
        let out_ded = exec_ded
            .execute_epoch(exec::SolveId::new(3), None, |w| u32::from(w.get()) * 2)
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
            Err(exec::ExecError::WorkerPanicked {
                worker,
                ..
            }) if worker == clock::WorkerId::new(2)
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
                    // Prove full drain before return: strong_count is back to 1.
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

        // Wait until worker 1 is genuinely in flight on the pool, then release it.
        entered_w1.wait();
        release_w1.wait();

        let bad_result = bad_handle.join().unwrap();
        assert!(matches!(
            bad_result,
            Err(exec::ExecError::WorkerPanicked { solve, .. }) if solve == exec::SolveId::new(100)
        ));
        // Full drain invariant: in-flight worker 1 completed before execute_epoch returned.
        assert!(in_flight_done.load(Ordering::Acquire));

        // Pool threads stay alive and healthy for subsequent and concurrent solves.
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
        // Every task that started running also finished before return.
        assert_eq!(
            entered.load(Ordering::Acquire),
            completed.load(Ordering::Acquire)
        );
    }
}
