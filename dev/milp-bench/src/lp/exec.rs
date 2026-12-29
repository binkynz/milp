//! Solver specification, deterministic worker [`Executor`], and comparison [`Arm`].

use std::sync::atomic::{AtomicUsize, Ordering};

use milp_core::clock::{RunLimits, Tallies};
use milp_core::exec::{Execution, WorkerCount};
use milp_simplex::{LpOutcome, Policy};

/// Validated deterministic LP solver specification.
#[derive(Clone, Copy, Debug)]
pub struct SolveSpec {
    policy: Policy,
    limits: RunLimits,
    threads: WorkerCount,
}

impl Default for SolveSpec {
    fn default() -> Self {
        Self::new()
    }
}

impl SolveSpec {
    /// Creates a default single-threaded unbounded specification.
    #[must_use]
    pub fn new() -> Self {
        Self {
            policy: Policy::new(),
            limits: RunLimits::unbounded(),
            threads: WorkerCount::ONE,
        }
    }

    /// Returns a copy with `policy` replaced.
    #[must_use]
    pub const fn with_policy(mut self, policy: Policy) -> Self {
        self.policy = policy;
        self
    }

    /// Returns a copy with `limits` replaced.
    #[must_use]
    pub const fn with_limits(mut self, limits: RunLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns a copy with intra-solve worker count `threads`.
    #[must_use]
    pub const fn with_threads(mut self, threads: WorkerCount) -> Self {
        self.threads = threads;
        self
    }

    /// Returns the configured [`Policy`].
    #[must_use]
    pub const fn policy(&self) -> &Policy {
        &self.policy
    }

    /// Returns the configured [`RunLimits`].
    #[must_use]
    pub const fn limits(&self) -> RunLimits {
        self.limits
    }

    /// Returns the [`Execution`] mode corresponding to `self.threads`.
    #[must_use]
    pub const fn execution(&self) -> Execution {
        if self.threads.get() == 1 {
            Execution::Inline
        } else {
            Execution::Dedicated(self.threads)
        }
    }
}

/// Deterministic bounded worker pool returning results in input order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Executor {
    workers: WorkerCount,
}

impl Executor {
    /// Creates an executor using up to `workers` OS threads.
    #[must_use]
    pub const fn new(workers: WorkerCount) -> Self {
        Self { workers }
    }

    /// Maps `f` over `items`, returning outputs strictly in canonical input order.
    pub fn map<T: Sync, R: Send>(&self, items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
        if self.workers.get() <= 1 || items.len() <= 1 {
            return items.iter().map(&f).collect();
        }
        let count = self.workers.as_usize().min(items.len());
        let next = AtomicUsize::new(0);
        let mut chunks: Vec<Vec<(usize, R)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..count)
                .map(|_| {
                    scope.spawn(|| {
                        let mut local = Vec::new();
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            let Some(item) = items.get(idx) else {
                                break;
                            };
                            local.push((idx, f(item)));
                        }
                        local
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        let mut ordered = Vec::with_capacity(items.len());
        for mut chunk in chunks.drain(..) {
            ordered.append(&mut chunk);
        }
        ordered.sort_unstable_by_key(|(idx, _)| *idx);
        ordered.into_iter().map(|(_, value)| value).collect()
    }
}

/// Named configuration arm passed to [`super::Instance::compare`].
#[derive(Clone, Copy, Debug)]
pub struct Arm<'a> {
    /// Human-readable label for this arm.
    pub name: &'a str,
    /// Solver policy to execute.
    pub policy: Policy,
}

/// Raw simplex outcome paired with deterministic execution tallies.
#[derive(Clone, Debug, PartialEq)]
pub struct SolveSample {
    /// Solver outcome.
    pub outcome: LpOutcome,
    /// Deterministic tallies recorded during the solve.
    pub tallies: Tallies,
}
