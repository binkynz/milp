//! Portfolio members, post-member heuristic passes, and shared builder/steering vocabulary.

pub(crate) mod beside;
pub mod blocks;
pub mod coverdrop;
pub mod crushed;
pub mod first_point;
pub mod guided_repair;
pub mod improve;
pub mod neighbourhood;
pub mod opendrop;
pub(crate) mod pass;
pub mod polish;
pub mod rescue;
pub mod search;
pub mod seed;
pub mod share;
pub mod start;
pub mod steered;

use std::rc::Rc;
use std::sync::Arc;

use milp_core::control::{tally, work};
use milp_core::invariant;
use milp_core::lp::hold as lp_hold;
use milp_core::model::{column, level, problem, row};
use milp_core::presolve::postsolve;
use milp_core::space::shared::Shared as _;
use milp_core::space::{hold, method as core_method, point, solution, start as core_start};

use crate::portfolio::method;
use crate::state;

/// Lazy problem builder invoked on a member's or pass's first run.
///
/// Returns `(problem, acceptor, entries_read)` or `None` when presolve or column staging found
/// the problem infeasible.
pub type Build<'p, A> =
    Box<dyn FnMut() -> Result<Option<(Arc<problem::MipProblem>, A, u64)>, invariant::Error> + 'p>;

/// Shared factory producing a fresh [`Build`] handle for each member or pass.
pub type Maker<'p, A> = Rc<dyn Fn() -> Build<'p, A> + 'p>;

/// Lazy reader returning the caller's original (pre-stage) problem, its [`Held`] lowering handle,
/// and the column-stage [`postsolve::Postsolve`] map.
pub type Original<'p> = Box<
    dyn FnMut() -> Result<
            Option<(
                Arc<problem::MipProblem>,
                Held<'p>,
                Arc<postsolve::Postsolve>,
            )>,
            invariant::Error,
        > + 'p,
>;

/// Portfolio method driven in deterministic slices by the sequential level runner.
pub trait Member<D: state::Domain> {
    /// Returns this member's domain method identifier.
    fn name(&self) -> D::Method;

    /// Returns whether this member still receives an opening slice after the level budget expires.
    fn setup(&self) -> Setup;

    /// Reads level-independent or opening metadata before applicability is queried.
    ///
    /// Returns the deterministic setup work spent (default `0`).
    fn open(&mut self, state: &mut state::MipState<D>) -> Result<work::Units, invariant::Error> {
        let _ = state;

        Ok(work::Units::new(0))
    }

    /// Completes deferred end-of-level work (such as proving a pending bound) once a level ends.
    ///
    /// Returns the deterministic work spent (default `0`).
    fn close(&mut self, state: &mut state::MipState<D>) -> Result<work::Units, invariant::Error> {
        let _ = state;

        Ok(work::Units::new(0))
    }

    /// Releases level-local allocations once a level finishes and steering points have been read.
    fn retire(&mut self, state: &state::MipState<D>) {
        let _ = state;
    }

    /// Reports whether this member is exact, bound-only, blocked, or unsuited at `level`.
    fn applicability(&self, level: level::Id) -> core_method::Applicability;

    /// Returns `true` while this member waits on external state before taking a slice.
    fn waits(&self, state: &state::MipState<D>) -> bool {
        let _ = state;

        false
    }

    /// Executes one deterministic work slice of at most `slice` units on `state`.
    fn advance(
        &mut self,
        state: &mut state::MipState<D>,
        slice: work::Units,
    ) -> Result<core_method::Progress, invariant::Error>;

    /// Returns optional past-share run-on work requested once the level's share expires.
    fn runs_on(&self, state: &state::MipState<D>) -> Option<work::Units> {
        let _ = state;

        None
    }

    /// Returns a floating-point steering point lent to post-member polish passes at the active level.
    fn steer(&self, state: &state::MipState<D>) -> Option<Steer> {
        let _ = state;

        None
    }

    /// Returns the warm-start LP basis for `level` in the member's formed problem coordinates.
    fn basis(&self, level: level::Id) -> Option<core_start::Start> {
        let _ = level;

        None
    }

    /// Runs an optional post-member feasibility-pump rescue pass on the member's already-formed
    /// root LP within `cap` work units when the level ended open with no incumbent.
    fn rescue_pump(
        &mut self,
        state: &mut state::MipState<D>,
        cap: work::Units,
    ) -> Result<work::Units, invariant::Error> {
        let _ = (state, cap);

        Ok(work::Units::new(0))
    }
}

/// Whether a portfolio member still receives its opening slice after a level's budget is spent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Setup {
    /// Opening pass still runs once budget is spent, booked as setup work.
    Charged,
    /// Runs strictly while budget remains.
    Never,
}

/// Floating-point steering point lent by a member to order post-member polish moves.
#[derive(Clone, Debug, PartialEq)]
pub enum Steer {
    /// Exact root LP vertex optimum from branch-and-bound.
    Vertex(point::Relaxed),
}

impl Steer {
    /// Returns the underlying relaxed primal point.
    pub fn point(&self) -> &point::Relaxed {
        match self {
            Steer::Vertex(point) => point,
        }
    }

    /// Returns the [`SteerKind`] discriminant for this steering point.
    pub fn kind(&self) -> SteerKind {
        match self {
            Steer::Vertex(_) => SteerKind::Vertex,
        }
    }
}

/// Discriminant naming a kind of [`Steer`] point for caller preference ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SteerKind {
    /// Exact root LP vertex optimum.
    Vertex,
}

/// Type-erased [`hold::HoldLowering`] handle over a caller's original problem.
#[derive(Clone)]
pub struct Held<'p> {
    lowering: Rc<dyn hold::HoldLowering + 'p>,
}

impl<'p> Held<'p> {
    /// Wraps a shared [`hold::HoldLowering`] trait object.
    pub fn new(lowering: Rc<dyn hold::HoldLowering + 'p>) -> Held<'p> {
        Held { lowering }
    }
}

impl hold::HoldLowering for Held<'_> {
    fn hold(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.lowering.hold(level, value)
    }

    fn cap(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.lowering.cap(level, value)
    }

    fn support(&self, level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        self.lowering.support(level)
    }
}

/// Cached implied-bound hold lowering shared across acceptors built over the same problem.
#[derive(Debug)]
pub struct Holds {
    implied: lp_hold::Implied,
}

impl Holds {
    /// Builds a shared implied-bound hold lowering over `problem`.
    pub fn new(problem: Arc<problem::MipProblem>) -> Holds {
        Holds {
            implied: lp_hold::Implied::new(problem),
        }
    }
}

impl hold::HoldLowering for Holds {
    fn hold(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.implied.hold(level, value)
    }

    fn cap(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.implied.cap(level, value)
    }

    fn support(&self, level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        self.implied.support(level)
    }
}

/// Disposition for a pre-retry construction trial candidate that meets the component's bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProbeOffer {
    /// Offer closing candidates immediately to close the component before retries start.
    Now,
    /// Hold closing candidates back for release after retry rounds or as rivals.
    Held,
}

/// Candidate found by a post-member pass, offered only when it strictly improves the incumbent value.
pub struct Rival<W> {
    solution: solution::Solution<W>,
    by: method::Kind,
}

impl<W> Rival<W> {
    /// Wraps `solution` attributed to method `by`.
    pub fn new(solution: solution::Solution<W>, by: method::Kind) -> Rival<W> {
        Rival { solution, by }
    }

    /// Offers the rival to `state` if its active-level value is strictly below the current incumbent.
    pub fn offer<D>(self, state: &mut state::MipState<D>)
    where
        D: state::Domain<Method = method::Kind, Witness = W>,
    {
        let level = state.level().id();
        let lower = state
            .domain()
            .rank(self.solution.proof().witness(), level)
            .map(|rank| state.domain().value(&rank))
            .zip(state.value())
            .is_some_and(|(value, incumbent)| value < incumbent);
        if !lower {
            return;
        }

        state.advancing(self.by);
        milp_core::space::shared::Shared::offer(state, self.solution);
    }
}

/// Optional work allowance remaining for a post-member polish pass (`None` means unbounded).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    left: Option<work::Units>,
}

impl Room {
    /// Creates a [`Room`] from an optional remaining work budget.
    pub fn new(left: Option<work::Units>) -> Room {
        Room { left }
    }

    /// Returns `true` when bounded to zero remaining units so the pass skips building and charging.
    pub fn is_spent(self) -> bool {
        self.left.is_some_and(|left| left.get() == 0)
    }

    /// Returns remaining units after deducting `spent`, or `None` when unbounded.
    pub fn left(self, spent: work::Units) -> Option<work::Units> {
        self.left.map(|left| left.less(spent))
    }

    /// Caps entry reading `limit` to what remains after charging `spent` units and `read` entries.
    pub fn limit(self, limit: u64, weights: work::Weights, spent: work::Units, read: u64) -> u64 {
        match self.left(spent) {
            Some(left) => limit.min(
                (left.get().saturating_mul(64) / u64::from(weights.polish_per_64.max(1)))
                    .saturating_sub(read),
            ),
            None => limit,
        }
    }
}

/// Selects the best closing trial candidate by next-level rank, preserving insertion order on ties.
pub struct Tied {
    then: level::Id,
}

impl Tied {
    /// Creates a tie-selector comparing candidates at next level `then`.
    pub fn new(then: level::Id) -> Tied {
        Tied { then }
    }

    /// Returns a singleton containing the candidate ranked best at `then`, or empty if `points` is empty.
    pub fn choose<D: state::Domain>(
        &self,
        domain: &D,
        points: Vec<solution::Solution<D::Witness>>,
    ) -> Vec<solution::Solution<D::Witness>> {
        points
            .into_iter()
            .map(|point| (domain.rank(point.proof().witness(), self.then), point))
            .min_by(|(left, _), (right, _)| match (left, right) {
                (Some(left), Some(right)) => left.cmp(right),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => std::cmp::Ordering::Equal,
            })
            .map(|(_, point)| point)
            .into_iter()
            .collect()
    }
}

/// Whether a pre-retry construction trial found a candidate meeting the component's bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Trial {
    /// At least one trial candidate met the bound.
    Closing,
    /// No trial candidate met the bound.
    Open,
}

impl Trial {
    /// Returns [`Trial::Closing`] if either trial closed.
    pub fn or(self, other: Trial) -> Trial {
        match (self, other) {
            (Trial::Open, Trial::Open) => Trial::Open,
            _ => Trial::Closing,
        }
    }
}

// Lowers held levels into caps on a member's problem and charges propagation entries once.
pub(crate) struct Lowered;

impl Lowered {
    pub(crate) fn of<D: state::Domain>(
        mip: &problem::MipProblem,
        lowering: &impl hold::HoldLowering,
        state: &mut state::MipState<D>,
        weights: work::Weights,
    ) -> Result<(hold::Caps, work::Units), invariant::Error> {
        let hold::Lowered { caps, read } = hold::Limits::of(mip, lowering, state.held())?;
        if read == 0 {
            return Ok((caps, work::Units::new(0)));
        }
        milp_core::space::shared::Shared::count(state, tally::Tally::propagation(read));

        Ok((caps, weights.propagation(read)))
    }
}
