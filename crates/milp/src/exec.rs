//! Parallel execution topology, caller-owned [`ThreadPool`], and cooperative [`CancelToken`].
//!
//! Solves are strictly prefix-deterministic under any chosen [`Execution`] mode (`Inline`,
//! [`Execution::Dedicated`], or [`Execution::Pool`]): multiple solves sharing a caller-owned
//! [`ThreadPool`] remain isolated while guaranteeing exact reproducibility for fixed options and
//! seed.

use std::fmt;

use thiserror::Error;

use milp_core::{clock, exec as core_exec};

/// Errors returned when configuring workers or spawning a caller-owned [`ThreadPool`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ExecError {
    /// Requested worker or thread count lay outside `min..=max`.
    #[error("worker count {count} exceeds allowed range {min}..={max}")]
    InvalidWorkerCount {
        /// Requested worker count.
        count: u16,
        /// Minimum allowed count.
        min: u16,
        /// Maximum allowed count.
        max: u16,
    },
    /// Thread pool configuration failed validation (for example empty or NUL name prefix or zero stack size).
    #[error("invalid thread pool configuration: {detail}")]
    InvalidPoolConfig {
        /// Diagnostic message.
        detail: &'static str,
    },
    /// Operating system failed to spawn worker threads for the pool.
    #[error("failed to spawn pool thread {index}: {reason}")]
    SpawnFailed {
        /// Zero-based thread index that failed to spawn.
        index: u16,
        /// OS error description.
        reason: String,
    },
    /// Thread pool was shut down and cannot accept new solves.
    #[error("thread pool has been shut down")]
    PoolShutDown,
    /// Cooperative cancellation fired during pool execution.
    #[error("solve was cancelled")]
    Cancelled,
    /// A worker panicked during barrier execution.
    #[error("solver worker panicked during parallel execution")]
    WorkerPanicked,
    /// Execution barrier detected duplicate solve registration.
    #[error("duplicate concurrent solve identifier submitted to thread pool")]
    DuplicateSolve,
}

impl ExecError {
    pub(crate) fn from_core(err: core_exec::ExecError) -> Self {
        match err {
            core_exec::ExecError::InvalidWorkerCount { count, min, max } => {
                Self::InvalidWorkerCount { count, min, max }
            }
            core_exec::ExecError::InvalidNamePrefix => Self::InvalidPoolConfig {
                detail: "thread name prefix contains an interior NUL byte",
            },
            core_exec::ExecError::InvalidStackSize => Self::InvalidPoolConfig {
                detail: "thread stack size must be non-zero",
            },
            core_exec::ExecError::SpawnFailed { index, reason } => {
                Self::SpawnFailed { index, reason }
            }
            core_exec::ExecError::PoolShutDown => Self::PoolShutDown,
            core_exec::ExecError::Cancelled { .. } => Self::Cancelled,
            core_exec::ExecError::WorkerPanicked { .. } => Self::WorkerPanicked,
            core_exec::ExecError::DuplicateSolve { .. } => Self::DuplicateSolve,
            _ => Self::PoolShutDown,
        }
    }
}

/// Checked logical/physical worker count bounded to `1..=1024`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkerCount(u16);

impl WorkerCount {
    /// Minimum permitted worker count (`1`).
    pub const MIN: u16 = core_exec::WorkerCount::MIN;
    /// Maximum permitted worker count (`1024`).
    pub const MAX: u16 = core_exec::WorkerCount::MAX;
    /// Single-worker inline count (`1`).
    pub const ONE: Self = Self(1);

    /// Validates `count` within `MIN..=MAX`.
    pub const fn new(count: u16) -> Result<Self, ExecError> {
        match Self::const_new(count) {
            Some(wc) => Ok(wc),
            None => Err(ExecError::InvalidWorkerCount {
                count,
                min: Self::MIN,
                max: Self::MAX,
            }),
        }
    }

    #[doc(hidden)]
    #[must_use]
    pub const fn const_new(count: u16) -> Option<Self> {
        if count < Self::MIN || count > Self::MAX {
            None
        } else {
            Some(Self(count))
        }
    }

    /// Returns the raw `u16` count.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }

    pub(crate) fn to_core(self) -> core_exec::WorkerCount {
        core_exec::WorkerCount::new(self.0).unwrap_or(core_exec::WorkerCount::ONE)
    }
}

impl Default for WorkerCount {
    fn default() -> Self {
        Self::ONE
    }
}

impl fmt::Display for WorkerCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.get())
    }
}

impl TryFrom<u16> for WorkerCount {
    type Error = ExecError;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

/// Configuration for creating a caller-owned bounded [`ThreadPool`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreadPoolConfig {
    /// Number of persistent OS threads spawned in the pool.
    pub threads: WorkerCount,
    /// Prefix used to name OS pool threads (`"<prefix>-<index>"`).
    pub name_prefix: String,
    /// Optional explicit stack size in bytes for each pool thread.
    pub stack_size: Option<usize>,
}

impl ThreadPoolConfig {
    /// Creates a pool configuration with `threads` persistent worker threads.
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

    /// Sets a custom stack size in bytes for each OS pool thread.
    #[must_use]
    pub const fn with_stack_size(mut self, bytes: usize) -> Self {
        self.stack_size = Some(bytes);
        self
    }
}

/// Cloneable handle to a bounded caller-owned solver thread pool.
///
/// Concurrent solves submitted to the same [`ThreadPool`] share OS worker threads without cross-solve
/// poisoning or global singleton state. Dropping all clones shuts the pool down cleanly after
/// in-flight tasks drain.
#[derive(Clone, Debug)]
pub struct ThreadPool {
    inner: core_exec::ThreadPool,
}

impl ThreadPool {
    /// Spawns a persistent thread pool with `threads` worker threads and default naming.
    pub fn new(threads: WorkerCount) -> Result<Self, ExecError> {
        Self::with_config(ThreadPoolConfig::new(threads))
    }

    /// Spawns a persistent thread pool configured by `config`.
    pub fn with_config(config: ThreadPoolConfig) -> Result<Self, ExecError> {
        let mut core_cfg = core_exec::ThreadPoolConfig::new(config.threads.to_core())
            .with_name_prefix(config.name_prefix);
        if let Some(bytes) = config.stack_size {
            core_cfg = core_cfg.with_stack_size(bytes);
        }
        let inner = core_exec::ThreadPool::new(core_cfg).map_err(ExecError::from_core)?;

        Ok(Self { inner })
    }

    /// Returns the configured OS worker thread count in this pool.
    #[must_use]
    pub fn threads(&self) -> WorkerCount {
        let count = u16::try_from(self.inner.thread_count()).unwrap_or(1);
        WorkerCount::const_new(count).unwrap_or(WorkerCount::ONE)
    }

    pub(crate) const fn as_core(&self) -> &core_exec::ThreadPool {
        &self.inner
    }
}

/// How logical solver workers execute during a solve.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub enum Execution {
    /// Run sequentially inline on the caller's thread (zero OS thread spawning).
    #[default]
    Inline,
    /// Spawn scoped dedicated threads for `workers - 1` helpers plus the calling thread.
    Dedicated(WorkerCount),
    /// Dispatch logical workers onto a caller-owned persistent [`ThreadPool`].
    Pool {
        /// Shared bounded thread pool handle.
        pool: ThreadPool,
        /// Logical workers per synchronization epoch.
        workers: WorkerCount,
    },
}

impl Execution {
    /// Returns the logical worker count implied by this execution mode.
    #[must_use]
    pub const fn workers(&self) -> WorkerCount {
        match self {
            Self::Inline => WorkerCount::ONE,
            Self::Dedicated(w) | Self::Pool { workers: w, .. } => *w,
        }
    }

    pub(crate) fn to_core(&self) -> core_exec::Execution {
        match self {
            Self::Inline => core_exec::Execution::Inline,
            Self::Dedicated(w) => core_exec::Execution::Dedicated(w.to_core()),
            Self::Pool { pool, workers } => core_exec::Execution::Pool {
                pool: pool.as_core().clone(),
                workers: workers.to_core(),
            },
        }
    }
}

/// Cloneable cooperative cancellation signal shared across threads.
///
/// Cancelling via [`CancelToken::cancel`] stops the solve cleanly while preserving any verified
/// incumbent solution (returning [`crate::outcome::Outcome::Feasible`] or
/// [`crate::outcome::Outcome::Unknown`]).
#[derive(Clone, Default)]
pub struct CancelToken {
    inner: clock::CancelToken,
}

impl CancelToken {
    /// Creates an unsignaled cancellation token.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: clock::CancelToken::new(),
        }
    }

    /// Signals cancellation to any solve observing this token.
    pub fn cancel(&self) {
        self.inner.cancel();
    }

    /// Returns `true` if cancellation has been signaled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }

    pub(crate) const fn as_core(&self) -> &clock::CancelToken {
        &self.inner
    }

    pub(crate) const fn from_core(inner: clock::CancelToken) -> Self {
        Self { inner }
    }
}

impl fmt::Debug for CancelToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CancelToken")
            .field("is_cancelled", &self.is_cancelled())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use crate::exec;

    #[test]
    fn pool_and_cancel_token_behave_cleanly() {
        assert!(exec::WorkerCount::new(0).is_err());
        let w2 = exec::WorkerCount::new(2).expect("2 workers valid");
        let pool = exec::ThreadPool::new(w2).expect("pool spawns");
        assert_eq!(pool.threads(), w2);

        let token = exec::CancelToken::new();
        assert!(!token.is_cancelled());
        token.cancel();
        assert!(token.is_cancelled());
    }
}
