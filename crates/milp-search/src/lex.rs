//! Lexicographic multi-level solve coordination over independent components.

pub mod case;
pub mod component;
pub mod levels;
pub(crate) mod pass;
pub mod polished;
pub mod post;
pub(crate) mod pre_search;
pub mod record;
pub mod session;
pub mod split;
pub mod watch;

pub(crate) mod suite;

#[cfg(feature = "testing")]
use std::cell::RefCell;

use milp_core::control::work;
use milp_core::invariant;
use milp_core::model::level;
use milp_core::space::{self, acceptor, hold};

use crate::ledger::{self, kept};
#[cfg(feature = "testing")]
use crate::member;
use crate::member::polish;
use crate::portfolio::{self, method};
use crate::state;

#[cfg(feature = "testing")]
thread_local! {
    static SHARES: RefCell<Option<Vec<Vec<(level::Id, work::Units)>>>> =
        const { RefCell::new(None) };
}

/// Thread-local test hook recording each component's allotted share per level.
///
/// Between [`Allotted::start`] and [`Allotted::take`] on the current thread, every share given to
/// a component is appended in component and level execution order.
#[cfg(feature = "testing")]
#[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
pub struct Allotted;

#[cfg(feature = "testing")]
#[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
impl Allotted {
    /// Begins recording component shares on the current thread, discarding any previous entries.
    pub fn start() {
        SHARES.with(|shares| *shares.borrow_mut() = Some(Vec::new()));
    }

    /// Stops recording and returns the shares collected per component on the current thread.
    pub fn take() -> Vec<Vec<(level::Id, work::Units)>> {
        SHARES.with(|shares| shares.borrow_mut().take().unwrap_or_default())
    }

    /// Appends one `(level, share)` pair for `component` when recording is active.
    pub fn keep(component: usize, level: level::Id, share: work::Units) {
        SHARES.with(|shares| {
            let mut shares = shares.borrow_mut();
            let Some(kept) = shares.as_mut() else {
                return;
            };
            if kept.len() <= component {
                kept.resize_with(component + 1, Vec::new);
            }
            if let Some(list) = kept.get_mut(component) {
                list.push((level, share));
            }
        });
    }
}

/// Deterministic tie-search work allowance for a session level.
///
/// Grants the configured allowance at the last level when every earlier level settled and every
/// fixed earlier level uses [`level::Rule::Exact`], reading only settings, level rules, and
/// prior records (never remaining budget).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Allowance {
    setting: Option<work::Units>,
}

impl Allowance {
    /// Creates an allowance policy from the configured optional work cap.
    pub fn new(setting: Option<work::Units>) -> Allowance {
        Allowance { setting }
    }

    /// Computes the tie-search allowance granted at `level` given `plan` and prior `records`.
    ///
    /// Fails if querying a fixed level's rule from `plan` violates an invariant.
    pub fn at<L>(
        &self,
        level: &LevelPlan<L>,
        plan: &dyn Plan<L>,
        records: &[record::Record],
    ) -> Result<Option<work::Units>, invariant::Error> {
        let Some(setting) = self.setting else {
            return Ok(None);
        };
        let last = level.position == level::Position::Last;
        let settled = records.iter().all(record::Record::settled);
        if !(last && settled) {
            return Ok(None);
        }
        for index in &level.fixes {
            if plan.rule(*index)? != level::Rule::Exact {
                return Ok(None);
            }
        }

        Ok(Some(setting))
    }
}

/// How a level's objective value combines across session components.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Combination {
    /// Values add across all components.
    Sum,
    /// Value is the maximum over participating components.
    Max,
}

/// Tracks past-share allowance draws across post-member polish passes at one level.
///
/// Bounds drawing passes to the configured share of `beyond` while accounting for non-drawing
/// passes that also consume the allowance so no later pass spends the same units twice.
pub struct Drawing {
    draw: polish::Draw,
    admitted: polish::Admitted,
    most: work::Units,
    drawn: work::Units,
    taken: work::Units,
}

impl Drawing {
    /// Creates a drawing ledger from `draw`, gate admission status, and remaining allowance `beyond`.
    pub fn new(draw: polish::Draw, admitted: polish::Admitted, beyond: work::Units) -> Drawing {
        Drawing {
            draw,
            admitted,
            most: draw.most(beyond),
            drawn: work::Units::new(0),
            taken: work::Units::new(0),
        }
    }

    /// Returns the remaining room for a pass in `part`, or `None` when the pass runs outside the allowance.
    pub fn room(&self, part: Option<polish::Part>) -> Option<work::Units> {
        part.and_then(|part| self.draw.room(part, self.admitted, self.most, self.used()))
    }

    /// Records `spent` as drawn when `room` was bounded and returns `spent` unchanged.
    pub fn spend(&mut self, room: Option<work::Units>, spent: work::Units) -> work::Units {
        if room.is_some() {
            self.drawn = self.drawn.add(spent);
        }

        spent
    }

    /// Records allowance work consumed by a pass outside the drawing passes.
    pub fn took(&mut self, taken: work::Units) {
        self.taken = self.taken.add(taken);
    }

    /// Returns the total work spent by drawing passes.
    pub fn drawn(&self) -> work::Units {
        self.drawn
    }

    /// Returns the total allowance work consumed at this level by drawing and non-drawing passes.
    pub fn used(&self) -> work::Units {
        self.drawn.add(self.taken)
    }
}

/// Terminal outcome of a lexicographic [`session::Session`] run.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum End {
    /// Every level finished and left every component with an incumbent.
    Solved {
        /// Records for all completed levels in plan order.
        records: Vec<record::Record>,
        /// Ranked stop cause across all level runs.
        ended: portfolio::Ended,
    },
    /// Some component was proven infeasible at a level (the infeasible level is omitted from `records`).
    Infeasible {
        /// Records for levels finished prior to infeasibility.
        records: Vec<record::Record>,
    },
    /// A level finished leaving at least one component without an incumbent.
    Unsolved {
        /// Records through the level that remained without an incumbent.
        records: Vec<record::Record>,
        /// Ranked stop cause across runs up to termination.
        ended: portfolio::Ended,
    },
    /// The job stopped due to a hard limit or memory budget at level `at`.
    Stopped {
        /// Records for every planned level, with `at` and all later levels marked open.
        records: Vec<record::Record>,
        /// Zero-based index of the level where the stop occurred.
        at: usize,
        /// Ranked stop cause including the job stop reason.
        ended: portfolio::Ended,
    },
}

/// How a component enters a level during a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Entry {
    /// First entry at the level, switching state and installing the tie allowance.
    Fresh,
    /// Retry entry for components still lacking an incumbent, keeping level state intact.
    Again,
}

/// One level entry in a session's lexicographic plan.
///
/// Carries the component problem's [`level::Id`], its [`level::Position`], indices of earlier
/// levels fixed by its rank, a caller label, and the [`Combination`] derived from the problem's
/// [`split::Split`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LevelPlan<L> {
    /// Objective level identifier in each component's problem.
    pub level: level::Id,
    /// Whether this level is earlier or the final tie-breaking level.
    pub position: level::Position,
    /// Indices of earlier planned levels whose holds this level's rank keeps fixed.
    pub fixes: Vec<usize>,
    /// Caller-supplied label printed in tracing spans.
    pub label: L,
    combine: Combination,
}

impl<L> LevelPlan<L> {
    /// Constructs a planned level deriving its [`Combination`] from `split`.
    pub fn new(
        split: split::Split<'_>,
        level: level::Id,
        position: level::Position,
        fixes: Vec<usize>,
        label: L,
    ) -> LevelPlan<L> {
        LevelPlan {
            level,
            position,
            fixes,
            label,
            combine: split.combination(level),
        }
    }

    /// Returns the [`level::View`] components switch to for this level.
    pub fn view(&self) -> level::View {
        level::View::new(self.level, self.position)
    }

    /// Returns how this level's value combines over components.
    pub fn combine(&self) -> Combination {
        self.combine
    }
}

/// Read-only observer of portfolio slices handed to a component.
pub trait Observer<D: ledger::Hook> {
    /// Called after each slice of a single-component run with the updated shared state.
    fn slice(
        &mut self,
        state: &state::MipState<kept::Kept<D>>,
        given: portfolio::Given<method::Kind>,
    );

    /// Called when a slice is handed to a member during a turn-based run.
    fn given(&mut self, given: portfolio::Given<method::Kind>);
}

/// Caller-supplied hold rules queried lazily by level index.
pub trait Plan<L> {
    /// Returns the [`level::Rule`] loosening the hold at level `index`.
    fn rule(&self, index: usize) -> Result<level::Rule, invariant::Error>;
}

/// Whether a pass left any component without an incumbent starved at its allotted share.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Starved {
    /// At least one component without an incumbent exhausted its share.
    Short,
    /// Every component without an incumbent finished its methods or closed its level within its share.
    Done,
}

impl Starved {
    /// Combines two starvation statuses, returning [`Starved::Short`] if either was starved.
    pub fn or(self, other: Starved) -> Starved {
        match (self, other) {
            (Starved::Done, Starved::Done) => Starved::Done,
            _ => Starved::Short,
        }
    }
}

/// Reason a level's first retry round terminated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stopped {
    /// Stopped under budget, exhaustion, incumbent arrival, safety net, or infeasibility.
    Spent,
    /// Stopped because a partial retry pass left every component's reading unchanged.
    Idle,
}

/// Test hook attached to a [`case::Case`] to intercept portfolio runs and slice transitions.
#[cfg(feature = "testing")]
#[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
pub trait Tap<D: ledger::Hook> {
    /// Optionally replaces the portfolio run for one level entry, returning its outcome.
    fn run(
        &mut self,
        _methods: &mut [Box<dyn member::Member<kept::Kept<D>> + '_>],
        _state: &mut state::MipState<kept::Kept<D>>,
        _budget: work::Units,
        _slice: work::Units,
    ) -> Option<Result<portfolio::Ended, invariant::Error>> {
        None
    }

    /// Called just before the portfolio scheduler begins running.
    fn opened(&mut self) {}

    /// Called after each slice of a single run once the observer has been notified.
    fn sliced(
        &mut self,
        _state: &state::MipState<kept::Kept<D>>,
        _given: &portfolio::Given<method::Kind>,
    ) {
    }

    /// Called during a turn slice before the observer receives the slice summary.
    fn turned(&mut self, _state: &state::MipState<kept::Kept<D>>) {}
}

/// Computes the aggregate tie-order verdict across all session components.
#[derive(Clone, Copy, Debug)]
pub struct Verdict;

impl Verdict {
    /// Aggregates [`state::Ties`] over `components`.
    ///
    /// Returns [`state::Ties::Canonical`] if every component proved its tie order,
    /// [`state::Ties::Unresolved`] if any hit its budget before proving ties, and
    /// [`state::Ties::Cut`] if ties were bounded solely by the tie allowance.
    pub fn of<'p, A, D>(components: &[component::Component<'p, A, D>]) -> state::Ties
    where
        A: acceptor::Acceptor + hold::HoldLowering + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
    {
        let read: Vec<state::Ties> = components.iter().map(component::Component::ties).collect();

        match (
            read.iter().all(|ties| *ties == state::Ties::Canonical),
            read.contains(&state::Ties::Unresolved),
        ) {
            (true, _) => state::Ties::Canonical,
            (false, true) => state::Ties::Unresolved,
            (false, false) => state::Ties::Cut,
        }
    }
}
