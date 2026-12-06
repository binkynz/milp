//! Parallel execution policies, bounded caller-owned thread pools, and cooperative cancellation.
//!
//! Wraps [`milp_core::exec`] so callers can run single-threaded inline (`Execution::Inline`),
//! scoped dedicated worker threads (`Execution::Dedicated`), or share a persistent [`ThreadPool`]
//! across concurrent solves (`Execution::Pool`), and coordinate shutdown via [`CancelToken`]. All
//! parallel barrier reductions occur in canonical worker order, preserving strict prefix determinism.
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.

use std::fmt;

use thiserror::Error;

use milp_core::{clock, exec as core_exec};

/// Cooperative thread-safe cancellation token shared across solver threads and callers.
///
/// Calling [`CancelToken::cancel`] signals the solver to halt promptly at the next deterministic
/// yield point without affecting any already-completed prefix.
#[derive(Clone, Debug, Default)]
pub struct CancelToken {
    inner: clock::CancelToken,
}

impl CancelToken {
    /// Creates a new unsignaled cancellation token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Signals cooperative cancellation to any solve observing this token.
    pub fn cancel(&self) {
        self.inner.cancel();
    }

    /// Returns `true` if [`CancelToken::cancel`] has been called on this token or any clone.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }

    pub(crate) const fn as_core(&self) -> &clock::CancelToken {
        &self.inner
    }
}

/// Checked logical/physical worker count bounded to `1..=1024`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkerCount(core_exec::WorkerCount);

impl WorkerCount {
    /// Minimum permitted worker count (`1`).
    pub const MIN: u16 = core_exec::WorkerCount::MIN;
    /// Maximum permitted worker count (`1024`).
    pub const MAX: u16 = core_exec::WorkerCount::MAX;
    /// Single-worker inline count (`1`).
    pub const ONE: Self = Self(core_exec::WorkerCount::ONE);

    /// Validates `count` in `WorkerCount::MIN..=WorkerCount::MAX`.
    pub fn new(count: u16) -> Result<Self, ExecError> {
        match core_exec::WorkerCount::new(count) {
            Ok(inner) => Ok(Self(inner)),
            Err(_) => Err(ExecError::InvalidWorkerCount {
                count,
                min: Self::MIN,
                max: Self::MAX,
            }),
        }
    }

    /// Returns the raw `u16` worker count.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get()
    }

    /// Returns the worker count as `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0.as_usize()
    }

    pub(crate) const fn to_core(self) -> core_exec::WorkerCount {
        self.0
    }
}

impl Default for WorkerCount {
    fn default() -> Self {
        Self::ONE
    }
}

impl fmt::Display for WorkerCount {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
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
    #[must_use]
    pub fn new(threads: WorkerCount) -> Self {
        Self {
            threads,
            name_prefix: String::from("milp-worker"),
            stack_size: None,
        }
    }

    /// Sets the OS thread name prefix.
    #[must_use]
    pub fn with_name_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.name_prefix = prefix.into();
        self
    }

    /// Sets an explicit stack size in bytes for each OS pool thread.
    #[must_use]
    pub const fn with_stack_size(mut self, bytes: usize) -> Self {
        self.stack_size = Some(bytes);
        self
    }
}

impl Default for ThreadPoolConfig {
    fn default() -> Self {
        Self::new(WorkerCount::ONE)
    }
}

/// Errors returned during thread-pool construction or parallel execution.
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
    /// Execution failed due to a worker panic or pool shutdown.
    #[error("{0}")]
    Runtime(String),
}

impl ExecError {
    pub(crate) fn from_core(err: core_exec::ExecError) -> Self {
        match err {
            core_exec::ExecError::InvalidWorkerCount { count, min, max } => {
                Self::InvalidWorkerCount { count, min, max }
            }
            core_exec::ExecError::InvalidNamePrefix => Self::InvalidNamePrefix,
            core_exec::ExecError::InvalidStackSize => Self::InvalidStackSize,
            core_exec::ExecError::SpawnFailed { index, reason } => {
                Self::SpawnFailed { index, reason }
            }
            other => Self::Runtime(other.to_string()),
        }
    }
}

/// Caller-owned bounded pool of persistent OS worker threads (`Clone` via `Arc`).
///
/// Dropping the last [`ThreadPool`] handle cleanly signals shutdown and joins every OS worker
/// thread before returning.
#[derive(Clone, Debug)]
pub struct ThreadPool {
    inner: core_exec::ThreadPool,
}

impl ThreadPool {
    /// Spawns a bounded persistent thread pool according to `config`.
    pub fn new(config: ThreadPoolConfig) -> Result<Self, ExecError> {
        let mut core_cfg = core_exec::ThreadPoolConfig::new(config.threads.to_core())
            .with_name_prefix(config.name_prefix);
        if let Some(stack) = config.stack_size {
            core_cfg = core_cfg.with_stack_size(stack);
        }
        core_exec::ThreadPool::new(core_cfg)
            .map(|inner| Self { inner })
            .map_err(ExecError::from_core)
    }

    /// Returns the number of persistent OS threads owned by this pool.
    #[must_use]
    pub fn thread_count(&self) -> usize {
        self.inner.thread_count()
    }

    pub(crate) fn to_core(&self) -> core_exec::ThreadPool {
        self.inner.clone()
    }
}

/// Execution policy determining how the solver dispatches logical workers per epoch.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub enum Execution {
    /// Execute single-threaded inline on the caller's thread with zero thread-pool overhead.
    #[default]
    Inline,
    /// Spawn scoped dedicated OS threads for `workers - 1` helpers plus the inline main worker.
    Dedicated(WorkerCount),
    /// Dispatch logical workers onto a caller-owned bounded [`ThreadPool`].
    Pool {
        /// Shared pool executing logical workers `1..workers`.
        pool: ThreadPool,
        /// Logical worker count per epoch.
        workers: WorkerCount,
    },
}

impl Execution {
    /// Constructs a pool execution policy borrowing `pool` with `workers` logical workers.
    #[must_use]
    pub fn pool(pool: &ThreadPool, workers: WorkerCount) -> Self {
        Self::Pool {
            pool: pool.clone(),
            workers,
        }
    }

    /// Returns the logical worker count configured by this execution mode.
    #[must_use]
    pub const fn workers(&self) -> WorkerCount {
        match self {
            Self::Inline => WorkerCount::ONE,
            Self::Dedicated(workers) | Self::Pool { workers, .. } => *workers,
        }
    }

    pub(crate) fn to_core(&self) -> core_exec::Execution {
        match self {
            Self::Inline => core_exec::Execution::Inline,
            Self::Dedicated(workers) => core_exec::Execution::Dedicated(workers.to_core()),
            Self::Pool { pool, workers } => core_exec::Execution::Pool {
                pool: pool.to_core(),
                workers: workers.to_core(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::exec;

    #[test]
    fn worker_count_and_pool_construction_validate_bounds() {
        assert!(exec::WorkerCount::new(0).is_err());
        assert!(exec::WorkerCount::new(1_025).is_err());
        let two = exec::WorkerCount::new(2).unwrap();
        assert_eq!(two.get(), 2);

        let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(two)).unwrap();
        assert_eq!(pool.thread_count(), 2);
        let policy = exec::Execution::Pool { pool, workers: two };
        assert_eq!(policy.workers(), two);

        let cancel = exec::CancelToken::new();
        assert!(!cancel.is_cancelled());
        cancel.cancel();
        assert!(cancel.is_cancelled());
    }
}
