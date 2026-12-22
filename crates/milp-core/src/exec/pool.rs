//! Persistent caller-owned OS thread pool implementation with per-solve fair queues, panic
//! isolation, and full in-flight barrier drain.

use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;

use crate::{clock, exec, util};

/// First identifier handed out by [`ThreadPool::next_solve_id`]; every `u32` value stays free for
/// identifiers chosen by callers.
const FIRST_ALLOCATED_SOLVE: u64 = 1 << 32;

thread_local! {
    static WORKER_DEPTH: Cell<u32> = const { Cell::new(0) };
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
    pub fn new(config: exec::ThreadPoolConfig) -> Result<ThreadPool, exec::ExecError> {
        if config.name_prefix.contains('\0') {
            return Err(exec::ExecError::InvalidNamePrefix);
        }
        if config.stack_size == Some(0) {
            return Err(exec::ExecError::InvalidStackSize);
        }

        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                solves: BTreeMap::new(),
                rr_cursor: exec::SolveId::new(0),
                shutdown: PoolShutdown::Running,
            }),
            work_available: Condvar::new(),
            next_solve: AtomicU64::new(FIRST_ALLOCATED_SOLVE),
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
                .map_err(|err| exec::ExecError::SpawnFailed {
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

    /// Allocates a fresh unique [`exec::SolveId`] from this pool's monotonic counter.
    ///
    /// Allocated identifiers start above `u32::MAX`, so they never collide with fixed identifiers
    /// in the `u32` range and concurrent phases never raise [`exec::ExecError::DuplicateSolve`].
    pub fn next_solve_id(&self) -> exec::SolveId {
        let id = self.inner.shared.next_solve.fetch_add(1, Ordering::Relaxed);
        exec::SolveId::new(id)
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
        solve: exec::SolveId,
        workers: exec::WorkerCount,
        cancel: Option<&clock::CancelToken>,
        task: F,
    ) -> Result<Vec<R>, exec::ExecError>
    where
        F: Fn(clock::WorkerId) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        if workers == exec::WorkerCount::ONE {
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
                    let mut guard = util::lock_unpoisoned(&results_ref);
                    if let Some(slot) = guard.get_mut(worker.index()) {
                        *slot = Some(out);
                    }
                }),
            });
        }

        {
            let mut state = util::lock_unpoisoned(&self.inner.shared.state);
            if state.shutdown == PoolShutdown::ShuttingDown {
                return Err(exec::ExecError::PoolShutDown);
            }
            if state.solves.contains_key(&solve) {
                return Err(exec::ExecError::DuplicateSolve { solve });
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

        let main_aborted = cancel.is_some_and(clock::CancelToken::is_cancelled) || {
            let state = util::lock_unpoisoned(&self.inner.shared.state);
            state
                .solves
                .get(&solve)
                .is_some_and(|queue| queue.health == QueueHealth::Poisoned)
        };
        if !main_aborted {
            let main_res = run_as_worker(|| task_arc(clock::WorkerId::MAIN));
            match main_res {
                Ok(out) => {
                    let mut guard = util::lock_unpoisoned(&results);
                    if let Some(slot) = guard.get_mut(clock::WorkerId::MAIN.index()) {
                        *slot = Some(out);
                    }
                }
                Err(_) => {
                    let mut state = util::lock_unpoisoned(&self.inner.shared.state);
                    if let Some(queue) = state.solves.get_mut(&solve) {
                        queue.health = QueueHealth::Poisoned;
                        queue.panicked_worker.get_or_insert(clock::WorkerId::MAIN);
                    }
                }
            }
        }

        let (panicked_worker, was_poisoned) = loop {
            let claimed = {
                let mut state = util::lock_unpoisoned(&self.inner.shared.state);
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
                && run_as_worker(queued.run).is_err()
            {
                let mut state = util::lock_unpoisoned(&self.inner.shared.state);
                if let Some(queue) = state.solves.get_mut(&solve) {
                    queue.health = QueueHealth::Poisoned;
                    queue.panicked_worker.get_or_insert(queued.worker);
                }
            }
        };

        std::mem::forget(drain_guard);

        if was_poisoned {
            return Err(exec::ExecError::WorkerPanicked {
                solve,
                worker: panicked_worker.unwrap_or(clock::WorkerId::MAIN),
            });
        }

        let mut guard = util::lock_unpoisoned(&results);
        let collected: Option<Vec<R>> = guard.iter_mut().map(Option::take).collect();
        match collected {
            Some(values) => Ok(values),
            None => Err(exec::ExecError::Cancelled { solve }),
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
            let mut state = util::lock_unpoisoned(&self.shared.state);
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
    solves: BTreeMap<exec::SolveId, SolveQueue>,
    rr_cursor: exec::SolveId,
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
    solve: exec::SolveId,
}

impl Drop for SolveDrainGuard {
    fn drop(&mut self) {
        let mut state = util::lock_unpoisoned(&self.shared.state);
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

struct WorkerDepthGuard {
    outer: u32,
}

impl WorkerDepthGuard {
    fn enter() -> WorkerDepthGuard {
        let outer = WORKER_DEPTH.get();
        WORKER_DEPTH.set(outer.saturating_add(1));
        WorkerDepthGuard { outer }
    }
}

impl Drop for WorkerDepthGuard {
    fn drop(&mut self) {
        WORKER_DEPTH.set(self.outer);
    }
}

/// Returns `true` while the current thread runs a task of a multi-worker epoch.
pub(super) fn inside_worker() -> bool {
    WORKER_DEPTH.get() > 0
}

/// Runs one multi-worker epoch task with [`inside_worker`] set, containing any panic.
fn run_as_worker<R>(task: impl FnOnce() -> R) -> thread::Result<R> {
    let _depth = WorkerDepthGuard::enter();
    catch_unwind(AssertUnwindSafe(task))
}

fn pick_fair_solve(state: &mut PoolState) -> Option<(exec::SolveId, QueuedTask)> {
    let target = state
        .solves
        .range(state.rr_cursor..)
        .chain(state.solves.range(..state.rr_cursor))
        .find(|(_, queue)| !queue.tasks.is_empty())
        .map(|(&id, _)| id)?;

    let queue = state.solves.get_mut(&target)?;
    let task = queue.tasks.pop_front()?;
    queue.in_flight = queue.in_flight.saturating_add(1);
    state.rr_cursor = exec::SolveId::new(target.get().wrapping_add(1));

    Some((target, task))
}

fn pool_worker_loop(shared: Arc<PoolShared>) {
    loop {
        let (solve, task, aborted) = {
            let mut state = util::lock_unpoisoned(&shared.state);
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

        // An aborted task is also dropped here, before the barrier is released: it may own the
        // last pool handle, which must never be dropped on one of the pool's own threads.
        let run = task.run;
        let panicked = run_as_worker(move || if aborted { drop(run) } else { run() }).is_err();

        {
            let mut state = util::lock_unpoisoned(&shared.state);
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

pub(super) fn run_inline_only<R, F>(
    solve: exec::SolveId,
    cancel: Option<&clock::CancelToken>,
    task: &F,
) -> Result<Vec<R>, exec::ExecError>
where
    F: Fn(clock::WorkerId) -> R,
{
    if cancel.is_some_and(clock::CancelToken::is_cancelled) {
        return Err(exec::ExecError::Cancelled { solve });
    }
    match catch_unwind(AssertUnwindSafe(|| task(clock::WorkerId::MAIN))) {
        Ok(value) => Ok(vec![value]),
        Err(_) => Err(exec::ExecError::WorkerPanicked {
            solve,
            worker: clock::WorkerId::MAIN,
        }),
    }
}

pub(super) fn run_dedicated<R, F>(
    solve: exec::SolveId,
    workers: exec::WorkerCount,
    cancel: Option<&clock::CancelToken>,
    task: &F,
) -> Result<Vec<R>, exec::ExecError>
where
    F: Fn(clock::WorkerId) -> R + Send + Sync,
    R: Send,
{
    if workers == exec::WorkerCount::ONE {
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
                match run_as_worker(|| task(worker)) {
                    Ok(value) => {
                        let mut guard = util::lock_unpoisoned(results_ref);
                        if let Some(slot) = guard.get_mut(worker.index()) {
                            *slot = Some(value);
                        }
                    }
                    Err(_) => {
                        let mut guard = util::lock_unpoisoned(panicked_ref);
                        guard.get_or_insert(worker);
                    }
                }
            });
        }

        if !cancel.is_some_and(clock::CancelToken::is_cancelled) {
            match run_as_worker(|| task(clock::WorkerId::MAIN)) {
                Ok(value) => {
                    let mut guard = util::lock_unpoisoned(&results);
                    if let Some(slot) = guard.get_mut(clock::WorkerId::MAIN.index()) {
                        *slot = Some(value);
                    }
                }
                Err(_) => {
                    let mut guard = util::lock_unpoisoned(&panicked);
                    guard.get_or_insert(clock::WorkerId::MAIN);
                }
            }
        }
    });

    if let Some(worker) = *util::lock_unpoisoned(&panicked) {
        return Err(exec::ExecError::WorkerPanicked { solve, worker });
    }

    let mut guard = util::lock_unpoisoned(&results);
    let collected: Option<Vec<R>> = guard.iter_mut().map(Option::take).collect();
    match collected {
        Some(values) => Ok(values),
        None => Err(exec::ExecError::Cancelled { solve }),
    }
}
