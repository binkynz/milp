//! Bounded execution modes, worker counts, solve identifiers, and optional thread pool.
//!
//! When the `threads` feature is disabled (including `wasm32-unknown-unknown` builds),
//! [`Execution::Inline`] remains available with zero OS-thread dependencies. When `threads`
//! is enabled, [`Execution::Dedicated`] and [`Execution::Pool`] dispatch logical workers
//! across scoped threads or a bounded fair round-robin [`ThreadPool`].

#[cfg(feature = "threads")]
mod pool;

use std::fmt;
use std::num::{NonZeroU16, NonZeroU64};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

#[cfg(feature = "threads")]
pub use self::pool::ThreadPool;
use crate::clock::CancelToken;
use crate::coord::WorkerId;

/// Checked logical/physical worker count bounded to `1..=1024`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct WorkerCount(NonZeroU16);

impl WorkerCount {
    /// Minimum permitted worker count (`1`).
    pub const MIN: u16 = 1;

    /// Maximum permitted worker count (`1024`).
    pub const MAX: u16 = 1_024;

    /// Single-worker inline count (`1`).
    pub const ONE: WorkerCount = WorkerCount(NonZeroU16::MIN);

    /// Validates `count` in `WorkerCount::MIN..=WorkerCount::MAX`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidWorkerCount`] if `count` is outside `MIN..=MAX`.
    pub const fn new(count: u16) -> Result<WorkerCount, Error> {
        if count > WorkerCount::MAX {
            return Err(Error::InvalidWorkerCount {
                count,
                min: WorkerCount::MIN,
                max: WorkerCount::MAX,
            });
        }
        match NonZeroU16::new(count) {
            Some(nz) => Ok(WorkerCount(nz)),
            None => Err(Error::InvalidWorkerCount {
                count,
                min: WorkerCount::MIN,
                max: WorkerCount::MAX,
            }),
        }
    }

    /// Validates a [`NonZeroU16`] against [`WorkerCount::MAX`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidWorkerCount`] if `count` exceeds [`WorkerCount::MAX`].
    pub const fn from_non_zero(count: NonZeroU16) -> Result<WorkerCount, Error> {
        if count.get() > WorkerCount::MAX {
            return Err(Error::InvalidWorkerCount {
                count: count.get(),
                min: WorkerCount::MIN,
                max: WorkerCount::MAX,
            });
        }
        Ok(WorkerCount(count))
    }

    /// Returns the raw `u16` worker count.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get()
    }

    /// Returns the underlying [`NonZeroU16`].
    #[must_use]
    pub const fn as_non_zero(self) -> NonZeroU16 {
        self.0
    }

    /// Returns the worker count as `usize`.
    #[must_use]
    pub fn as_usize(self) -> usize {
        crate::util::u16_to_usize(self.0.get())
    }
}

impl fmt::Display for WorkerCount {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Unique identifier partitioning concurrent solves sharing a pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SolveId {
    /// Caller-supplied identifier in the `u32` namespace.
    Caller(u32),
    /// Pool-allocated identifier disjoint from [`SolveId::Caller`].
    Pool(NonZeroU64),
}

impl fmt::Display for SolveId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolveId::Caller(id) => write!(formatter, "solve#c{id}"),
            SolveId::Pool(id) => write!(formatter, "solve#p{id}"),
        }
    }
}

/// Configuration for constructing a bounded [`ThreadPool`].
#[cfg(feature = "threads")]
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

#[cfg(feature = "threads")]
impl ThreadPoolConfig {
    /// Creates a pool configuration with `threads` OS threads and default naming.
    #[must_use]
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
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// Requested worker count lay outside `min..=max`.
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
    /// Epoch aborted because a worker panicked; other solves remain isolated.
    #[error("{}", format_worker_panic(*solve, *worker))]
    WorkerPanicked {
        /// Affected solve identifier.
        solve: SolveId,
        /// First logical worker observed panicking, if identified.
        worker: Option<WorkerId>,
    },
    /// Epoch halted early because cancellation was signaled.
    #[error("{solve} cancelled")]
    Cancelled {
        /// Cancelled solve identifier.
        solve: SolveId,
    },
    /// Pool is shutting down and cannot accept new work.
    #[error("thread pool is shutting down")]
    PoolShutDown,
}

/// Explicit worker context supplied to epoch callbacks, exposing only its [`WorkerId`] and an
/// inline nested executor so nested pool deadlocks are structurally impossible.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkerCtx {
    worker: WorkerId,
}

impl WorkerCtx {
    /// Logical identifier of the executing worker.
    #[must_use]
    pub const fn worker(self) -> WorkerId {
        self.worker
    }

    /// Always-inline nested executor safe to use inside any worker task.
    #[must_use]
    pub const fn inline_execution(self) -> Execution {
        Execution::Inline
    }
}

/// Execution policy selecting how logical workers are dispatched per epoch.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Execution {
    /// Single-threaded inline execution on the caller's thread (WASM-safe, zero spawning).
    Inline,
    /// Scoped dedicated OS threads for workers `1..workers` plus inline main worker.
    #[cfg(feature = "threads")]
    Dedicated(WorkerCount),
    /// Shared caller-owned bounded [`ThreadPool`] with fair `SolveId` round-robin scheduling.
    #[cfg(feature = "threads")]
    Pool {
        /// Shared thread pool executing helper workers.
        pool: ThreadPool,
        /// Logical worker count per epoch.
        workers: WorkerCount,
    },
}

impl Execution {
    /// Returns the configured logical worker count.
    #[must_use]
    pub const fn workers(&self) -> WorkerCount {
        match self {
            Execution::Inline => WorkerCount::ONE,
            #[cfg(feature = "threads")]
            Execution::Dedicated(workers) | Execution::Pool { workers, .. } => *workers,
        }
    }

    /// Allocates a unique [`SolveId`] for an epoch sharing this execution's pool.
    #[must_use]
    pub fn next_solve_id(&self) -> SolveId {
        match self {
            Execution::Inline => SolveId::Caller(0),
            #[cfg(feature = "threads")]
            Execution::Dedicated(_) => SolveId::Caller(0),
            #[cfg(feature = "threads")]
            Execution::Pool { pool, .. } => pool.next_solve_id(),
        }
    }

    /// Returns a nested execution mode capped at `min(self.workers(), max_workers)`.
    ///
    /// Inside any task of a multi-worker epoch, this always collapses to [`Execution::Inline`]
    /// so nested phases never deadlock pool threads or depend on thread scheduling.
    #[must_use]
    pub fn sub_executor(&self, max_workers: WorkerCount) -> Execution {
        let workers = self.workers().min(max_workers);
        if workers == WorkerCount::ONE {
            return Execution::Inline;
        }
        #[cfg(feature = "threads")]
        if pool::inside_worker() {
            return Execution::Inline;
        }

        match self {
            Execution::Inline => Execution::Inline,
            #[cfg(feature = "threads")]
            Execution::Dedicated(_) => Execution::Dedicated(workers),
            #[cfg(feature = "threads")]
            Execution::Pool { pool, .. } => Execution::Pool {
                pool: pool.clone(),
                workers,
            },
        }
    }

    /// Executes one synchronous epoch across `self.workers()` logical workers, returning
    /// results in ascending [`WorkerId`] order.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if cancelled, a worker panics, or pool dispatch fails.
    pub fn execute_epoch<R, F>(
        &self,
        solve: SolveId,
        cancel: Option<&CancelToken>,
        task: F,
    ) -> Result<Vec<R>, Error>
    where
        F: Fn(WorkerId) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        match self {
            Execution::Inline => run_inline_only(solve, cancel, &task),
            #[cfg(feature = "threads")]
            Execution::Dedicated(workers) => pool::run_dedicated(solve, *workers, cancel, &task),
            #[cfg(feature = "threads")]
            Execution::Pool { pool, workers } => pool.execute_epoch(solve, *workers, cancel, task),
        }
    }

    /// Executes one synchronous epoch sharing a single `Arc<S>` immutable input bundle across all
    /// workers and supplying each callback an explicit [`WorkerCtx`].
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if cancelled, a worker panics, or pool dispatch fails.
    pub fn execute_epoch_with<S, R, F>(
        &self,
        solve: SolveId,
        cancel: Option<&CancelToken>,
        shared: Arc<S>,
        task: F,
    ) -> Result<Vec<R>, Error>
    where
        S: Send + Sync + 'static,
        R: Send + 'static,
        F: Fn(WorkerCtx, &S) -> R + Send + Sync + 'static,
    {
        self.execute_epoch(solve, cancel, move |worker| {
            task(WorkerCtx { worker }, &shared)
        })
    }
}

pub(crate) fn run_inline_only<R, F>(
    solve: SolveId,
    cancel: Option<&CancelToken>,
    task: &F,
) -> Result<Vec<R>, Error>
where
    F: Fn(WorkerId) -> R,
{
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return Err(Error::Cancelled { solve });
    }
    match catch_unwind(AssertUnwindSafe(|| task(WorkerId::MAIN))) {
        Ok(value) => Ok(vec![value]),
        Err(_) => Err(Error::WorkerPanicked {
            solve,
            worker: Some(WorkerId::MAIN),
        }),
    }
}

fn format_worker_panic(solve: SolveId, worker: Option<WorkerId>) -> String {
    match worker {
        Some(worker) => format!("{solve} aborted due to panic in {worker}"),
        None => format!("{solve} aborted due to panic in an unidentified worker"),
    }
}
