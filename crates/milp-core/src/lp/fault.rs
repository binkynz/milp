//! Thread-local engine fault injection hook (feature `testing` only).

use std::cell::Cell;
use std::fmt;

use crate::invariant;

thread_local! {
    static FAULT: Cell<Fault> = const { Cell::new(Fault::OFF) };
}

/// Thread-local engine fault injector for containment integration tests.
///
/// Counts dives and node solves from zero after [`Fault::set`], replacing the targeted solve's
/// result with an [`invariant::Error`] of origin [`invariant::Origin::Engine`] or skipping a
/// planned dive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    plan: Plan,
    containment: Containment,
    dives: u32,
    solves: u32,
    nodes: u32,
    fired: u32,
}

impl Fault {
    const OFF: Fault = Fault {
        plan: Plan::Off,
        containment: Containment::Ruled,
        dives: 0,
        solves: 0,
        nodes: 0,
        fired: 0,
    };

    /// Installs a new fault `plan` and `containment` policy on the current thread, resetting all
    /// counters to zero.
    pub fn set(plan: Plan, containment: Containment) {
        FAULT.with(|fault| {
            fault.set(Fault {
                plan,
                containment,
                ..Fault::OFF
            })
        });
    }

    /// Disables fault injection on the current thread and resets all counters.
    pub fn clear() {
        FAULT.with(|fault| fault.set(Fault::OFF));
    }

    /// Returns how many solve results have been replaced by an injected fault since [`Fault::set`].
    pub fn fired() -> u32 {
        FAULT.with(|fault| fault.get().fired)
    }

    /// Returns the active [`Containment`] mode on the current thread.
    pub fn containment() -> Containment {
        FAULT.with(|fault| fault.get().containment)
    }

    /// Records the start of a heuristic dive and returns whether the plan skips it.
    pub fn skips() -> bool {
        FAULT.with(|fault| {
            let now = fault.get();
            fault.set(Fault {
                dives: now.dives.saturating_add(1),
                solves: 0,
                ..now
            });

            now.plan == Plan::Skip { dive: now.dives }
        })
    }

    /// Intercepts a heuristic dive LP solve result, returning an injected engine error if planned.
    pub fn dived<T>(solved: Result<T, invariant::Error>) -> Result<T, invariant::Error> {
        let due = FAULT.with(|fault| {
            let now = fault.get();
            let dive = now.dives.saturating_sub(1);
            let due = now.plan
                == Plan::Dive {
                    dive,
                    solve: now.solves,
                };
            fault.set(Fault {
                solves: now.solves.saturating_add(1),
                fired: now.fired.saturating_add(u32::from(due)),
                ..now
            });

            due
        });

        match due {
            true => Err(Fault::error(&"search::heuristic::step")),
            false => solved,
        }
    }

    /// Intercepts a node LP solve result, returning an injected engine error if planned.
    pub fn solved<T>(solved: Result<T, invariant::Error>) -> Result<T, invariant::Error> {
        let due = FAULT.with(|fault| {
            let now = fault.get();
            let due = now.plan == Plan::Node { solve: now.nodes };
            fault.set(Fault {
                nodes: now.nodes.saturating_add(1),
                fired: now.fired.saturating_add(u32::from(due)),
                ..now
            });

            due
        });

        match due {
            true => Err(Fault::error(&"search::chunk::solve")),
            false => solved,
        }
    }

    fn error(at: &'static &'static str) -> invariant::Error {
        invariant::Error::engine(at, &Injected)
    }
}

/// Controls whether a heuristic's engine error is contained under debug assertions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Containment {
    /// Follow the build's normal rule (propagate in debug builds, contain in release builds).
    Ruled,
    /// Force containment even when debug assertions are enabled.
    Forced,
}

/// Synthetic engine invariant error cause injected by [`Fault`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Injected;

impl fmt::Display for Injected {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an engine fault a test injected")
    }
}

impl invariant::Cause for Injected {
    fn origin(&self) -> invariant::Origin {
        invariant::Origin::Engine
    }
}

/// Fault injection schedule counting dives and node solves from zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// Inject no faults.
    Off,
    /// Replace solve `solve` within dive `dive` with an engine error.
    Dive {
        /// Zero-based dive index.
        dive: u32,
        /// Zero-based solve index within the dive.
        solve: u32,
    },
    /// Skip dive `dive` as if it were not scheduled.
    Skip {
        /// Zero-based dive index.
        dive: u32,
    },
    /// Replace node LP solve `solve` with an engine error.
    Node {
        /// Zero-based node LP solve index.
        solve: u32,
    },
}
