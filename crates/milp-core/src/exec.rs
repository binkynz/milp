//! Bounded caller-owned execution thread pool and solve-partitioned epoch barrier scheduling.
//!
//! Provides [`EpochExecutor`] trait isolation, [`Execution`] modes (`Inline`, `Dedicated`, and
//! `Pool`), and a cloneable [`ThreadPool`] handle backed by persistent `std::thread` workers with
//! [`SolveId`]-partitioned fair round-robin task queues. Inside an epoch, [`clock::WorkerId::MAIN`]
//! executes inline and performs barrier work-helping strictly on unclaimed tasks of its own
//! [`SolveId`]. Every task runs inside `std::panic::catch_unwind`, isolating panics to that solve's
//! barrier while keeping OS pool threads alive and ensuring full in-flight drain before return.

mod pool;
#[cfg(test)]
mod tests;

use std::fmt;

use thiserror::Error;

use crate::clock;

pub use pool::ThreadPool;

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

/// Caller-owned deterministic epoch executor seam decoupling solver loops from OS thread lifetime.
pub trait EpochExecutor: Send + Sync {
    /// Returns the logical worker count configured for each epoch.
    fn worker_count(&self) -> WorkerCount;

    /// Executes one synchronous epoch across `worker_count()` logical workers in canonical
    /// [`clock::WorkerId`] order, draining all tasks before returning.
    fn run_epoch<R, F>(
        &self,
        solve: SolveId,
        cancel: Option<&clock::CancelToken>,
        task: F,
    ) -> Result<Vec<R>, ExecError>
    where
        F: Fn(clock::WorkerId) -> R + Send + Sync + 'static,
        R: Send + 'static;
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

    /// Returns an epoch identifier that no other solve sharing this execution's threads is using.
    ///
    /// Only a [`ThreadPool`] is shared between solves; the other modes always return `0`.
    pub fn next_solve_id(&self) -> SolveId {
        match self {
            Execution::Inline | Execution::Dedicated(_) => SolveId::new(0),
            Execution::Pool { pool, .. } => pool.next_solve_id(),
        }
    }

    /// Returns an execution mode for a nested phase, capped at
    /// `min(self.workers(), max_workers)` logical workers.
    ///
    /// Inside any task of a multi-worker epoch this is always [`Execution::Inline`], whichever OS
    /// thread runs the task: pool epochs must not be nested in pool workers, and the result must
    /// not depend on thread scheduling. A one-worker result is also [`Execution::Inline`].
    #[must_use]
    pub fn sub_executor(&self, max_workers: WorkerCount) -> Execution {
        let workers = self.workers().min(max_workers);
        if workers == WorkerCount::ONE || pool::inside_worker() {
            return Execution::Inline;
        }

        match self {
            Execution::Inline => Execution::Inline,
            Execution::Dedicated(_) => Execution::Dedicated(workers),
            Execution::Pool { pool, .. } => Execution::Pool {
                pool: pool.clone(),
                workers,
            },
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
            Execution::Inline => pool::run_inline_only(solve, cancel, &task),
            Execution::Dedicated(workers) => pool::run_dedicated(solve, *workers, cancel, &task),
            Execution::Pool { pool, workers } => pool.execute_epoch(solve, *workers, cancel, task),
        }
    }
}

impl EpochExecutor for Execution {
    fn worker_count(&self) -> WorkerCount {
        self.workers()
    }

    fn run_epoch<R, F>(
        &self,
        solve: SolveId,
        cancel: Option<&clock::CancelToken>,
        task: F,
    ) -> Result<Vec<R>, ExecError>
    where
        F: Fn(clock::WorkerId) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        self.execute_epoch(solve, cancel, task)
    }
}
