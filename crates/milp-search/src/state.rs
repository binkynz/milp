//! Shared per-component solve state (`MipState<D>`), domain hook trait, incumbents, progress
//! readings, and last-level tie-search accounting.

mod transition {
    //! Enforce held limits on offered and released incumbents, drop stale fixings across level switches, and advance last-level tie-search cutoff from work spent alone, because unchecked incumbents or budget-dependent cutoffs would break exactness and prefix determinism.

    use milp_core::certificate::proof;
    use milp_core::control::{job, work};
    use milp_core::model::{level, value};
    use milp_core::space::{change, fixing, hold, record, shared, solution, validity};

    use crate::state;

    impl<D: state::Domain> state::MipState<D> {
        /// Creates an empty shared solve state at `level` with `running` as the initial active method.
        pub fn new(domain: D, level: level::View, running: D::Method) -> state::MipState<D> {
            state::MipState {
                hooks: state::StateHooks {
                    domain,
                    job: None,
                    own: None,
                },
                level: state::LevelState {
                    view: level,
                    incumbent: None,
                    bound: None,
                    ties: state::Ties::Unresolved,
                    held: Vec::new(),
                    fixings: state::Fixings::default(),
                    tie_search: state::TieSearch::new(None),
                    started: None,
                },
                work: state::WorkMeter {
                    spent: work::Units::new(0),
                    apart: work::Units::new(0),
                    past: work::Units::new(0),
                    share: None,
                    beyond: None,
                },
                attribution: state::Attribution {
                    running,
                    found_by: None,
                    proved_by: None,
                    guided: None,
                },
            }
        }

        /// Restricts bound raises and column fixings to methods accepted by `own`.
        ///
        /// Incumbent offers continue to be accepted from every method.
        pub fn own(&mut self, own: fn(D::Method) -> bool) {
            self.hooks.own = Some(own);
        }

        /// Records that first-point setup stages failed to find an incumbent at `level` under `holds`.
        pub fn start_failed_at(&mut self, level: level::Id, holds: usize) {
            self.level.started = Some(state::StartMark { level, holds });
        }

        /// Attaches the solve `job` whose clock receives every subsequent work charge.
        pub fn lend(&mut self, job: job::Job) {
            self.hooks.job = Some(job);
        }

        /// Returns the attached solve job, if any.
        pub fn job(&self) -> Option<&job::Job> {
            self.hooks.job.as_ref()
        }

        /// Returns an immutable reference to the domain hooks.
        pub fn domain(&self) -> &D {
            &self.hooks.domain
        }

        /// Returns a mutable reference to the domain hooks.
        pub fn domain_mut(&mut self) -> &mut D {
            &mut self.hooks.domain
        }

        /// Returns the current incumbent, if any.
        pub fn incumbent(&self) -> Option<&state::Incumbent<D::Witness, D::Rank>> {
            self.level.incumbent.as_ref()
        }

        /// Returns the incumbent's objective value at the running level, if an incumbent exists.
        pub fn value(&self) -> Option<value::Value> {
            self.level
                .incumbent
                .as_ref()
                .map(|incumbent| self.hooks.domain.value(incumbent.rank()))
        }

        /// Returns the best proven dual bound at the running level, if any.
        pub fn bound(&self) -> Option<proof::Proven> {
            self.level.bound
        }

        /// Returns the tie-break optimality status at the running level.
        pub fn ties(&self) -> state::Ties {
            self.level.ties
        }

        /// Returns the held objective limits from earlier finished levels.
        pub fn held(&self) -> &[hold::Hold] {
            &self.level.held
        }

        /// Returns total deterministic work spent on this component.
        pub fn spent(&self) -> work::Units {
            self.work.spent
        }

        /// Returns the subset of spent work set aside from member shares.
        pub fn apart(&self) -> work::Units {
            self.work.apart
        }

        /// Marks `units` of already-charged work as set aside from member shares.
        pub fn set_aside(&mut self, units: work::Units) {
            self.work.apart = self.work.apart.add(units);
        }

        /// Returns the subset of set-aside work charged past every level share.
        pub fn past(&self) -> work::Units {
            self.work.past
        }

        /// Marks `units` of set-aside work as charged past every level share.
        pub fn set_past(&mut self, units: work::Units) {
            self.work.past = self.work.past.add(units);
        }

        /// Charges `units` to the job clock (if lent) and advances this state's work and tie meter.
        pub fn charge(&mut self, units: work::Units) {
            if let Some(job) = &self.hooks.job {
                job.charge(units);
            }
            self.carry(units);
        }

        /// Books `units` as spent on this component without re-charging the job clock.
        pub fn carry(&mut self, units: work::Units) {
            self.work.spent = self.work.spent.add(units);
            let closure = self.reading().closed();
            self.level.tie_search = self.level.tie_search.charged(closure, self.work.spent);
            if closure == state::Closure::Tied && self.level.tie_search.used(self.work.spent) {
                self.level.ties = state::Ties::Cut;
            }
        }

        /// Charges post-schedule polish `units` to the job clock and `spent` without advancing
        /// `tie_search` or mutating `ties`.
        pub fn charge_post(&mut self, units: work::Units) {
            if let Some(job) = &self.hooks.job {
                job.charge(units);
            }
            self.work.spent = self.work.spent.add(units);
        }

        /// Configures the post-proof tie-search work allowance for the running level.
        pub fn allow(&mut self, allowance: Option<work::Units>) {
            self.level.tie_search = state::TieSearch::new(allowance);
        }

        /// Sets the running level's nominal work share for member self-sizing.
        pub fn portion(&mut self, share: Option<work::Units>) {
            self.work.share = share;
        }

        /// Returns the running level's nominal work share, if set.
        pub fn share(&self) -> Option<work::Units> {
            self.work.share
        }

        /// Sets the remaining allowance for work past every share before a level run.
        pub fn allow_past(&mut self, beyond: Option<work::Units>) {
            self.work.beyond = beyond;
        }

        /// Returns the remaining allowance for work past every share, if set.
        pub fn beyond(&self) -> Option<work::Units> {
            self.work.beyond
        }

        /// Returns the last-level tie-search meter.
        pub fn tie_search(&self) -> state::TieSearch {
            self.level.tie_search
        }

        /// Returns the method that found the current incumbent, if any.
        pub fn found_by(&self) -> Option<D::Method> {
            self.attribution.found_by
        }

        /// Returns the method that proved the current bound, if any.
        pub fn proved_by(&self) -> Option<D::Method> {
            self.attribution.proved_by
        }

        /// Publishes a floating-point steering point for sibling members at the running level.
        pub fn guide(&mut self, guided: state::Guided) {
            self.attribution.guided = Some(guided);
        }

        /// Returns the latest published steering point at the running level, if any.
        pub fn guided(&self) -> Option<&state::Guided> {
            self.attribution.guided.as_ref()
        }

        /// Sets the currently advancing portfolio method for attribution and notifies the domain.
        pub fn advancing(&mut self, by: D::Method) {
            self.attribution.running = by;
            self.hooks.domain.advancing(by);
        }

        /// Evaluates what objective value `witness` would receive at the running level if admissible
        /// under every held limit, without mutating state.
        pub fn worth(&self, witness: &D::Witness) -> Option<value::Value> {
            let rank = self.hooks.domain.rank(witness, self.level.view.id())?;

            self.within(witness).then(|| self.hooks.domain.value(&rank))
        }

        /// Offers a candidate `solution`, adopting it if it meets all held limits and strictly
        /// improves on the incumbent's rank at the running level.
        pub fn offer(&mut self, solution: solution::Solution<D::Witness>) -> shared::Offered {
            let level = self.level.view.id();
            let witness = solution.proof().witness();
            let Some(rank) = self.hooks.domain.rank(witness, level) else {
                return shared::Offered::Kept;
            };
            if !self.within(witness) {
                return shared::Offered::Kept;
            }
            let value = self.hooks.domain.value(&rank);
            if self
                .level
                .incumbent
                .as_ref()
                .is_some_and(|incumbent| *incumbent.rank() <= rank)
            {
                tracing::debug!(method = ?self.attribution.running, level = level.get(), value = value.integral(), "offer");
                return shared::Offered::Kept;
            }

            tracing::info!(method = ?self.attribution.running, level = level.get(), value = value.integral(), "incumbent");
            self.hooks
                .domain
                .found(self.attribution.running, level, value);
            self.level.incumbent = Some(state::Incumbent::new(solution, rank, value));
            self.attribution.found_by = Some(self.attribution.running);
            shared::Offered::Improved
        }

        /// Replaces the incumbent after the level loop from dominance-safe post-schedule polish.
        ///
        /// Truncates held limits to `keep_holds`, resets tie and steering state, and clears the last
        /// level's bound, prover, and fixings when `suffix` is [`state::Suffix::InvalidateLast`].
        pub fn replace_incumbent(
            &mut self,
            solution: solution::Solution<D::Witness>,
            keep_holds: usize,
            suffix: state::Suffix,
        ) -> shared::Offered {
            let level = self.level.view.id();
            let Some(rank) = self.hooks.domain.rank(solution.proof().witness(), level) else {
                return shared::Offered::Kept;
            };
            let value = self.hooks.domain.value(&rank);
            tracing::info!(
                method = ?self.attribution.running,
                level = level.get(),
                value = value.integral(),
                "post_incumbent"
            );
            self.hooks
                .domain
                .found(self.attribution.running, level, value);
            self.level.incumbent = Some(state::Incumbent::new(solution, rank, value));
            self.attribution.found_by = Some(self.attribution.running);
            self.level.held.truncate(keep_holds);
            self.level.ties = state::Ties::Unresolved;
            self.level.tie_search = state::TieSearch::new(None);
            self.attribution.guided = None;
            if suffix == state::Suffix::InvalidateLast {
                self.level.bound = None;
                self.attribution.proved_by = None;
                self.level.fixings = state::Fixings::default();
            }

            shared::Offered::Improved
        }

        /// Raises the running level's proven bound when owned and strictly stronger than the current
        /// bound.
        pub fn raise(&mut self, bound: proof::Proven) -> shared::Raised {
            if !self.owned() || self.level.bound.is_some_and(|current| current >= bound) {
                tracing::debug!(method = ?self.attribution.running, level = self.level.view.id().get(), bound = ?bound, "raise");
                return shared::Raised::Kept;
            }

            self.level.bound = Some(bound);
            self.attribution.proved_by = Some(self.attribution.running);
            tracing::info!(method = ?self.attribution.running, level = self.level.view.id().get(), bound = ?bound, "bound");
            self.hooks.domain.proved(self.level.view.id(), bound);
            shared::Raised::Raised
        }

        /// Marks the current incumbent as proven rank-minimal among equal-value solutions.
        pub fn resolve(&mut self) {
            self.level.ties = state::Ties::Canonical;
        }

        /// Returns a progress snapshot of the running level.
        pub fn reading(&self) -> state::Reading {
            state::Reading::new(
                self.value(),
                self.level.bound,
                self.level.view.position(),
                self.level.ties,
            )
        }

        /// Advances the state to `level`, re-ranking any existing incumbent and dropping expired
        /// fixings.
        pub fn switch(&mut self, level: level::View) {
            self.level.view = level;
            self.level.bound = None;
            self.level.tie_search = state::TieSearch::new(None);
            self.work.share = None;
            self.level.ties = state::Ties::Unresolved;
            self.level.fixings = self.level.fixings.kept(level.id());
            self.attribution.guided = None;
            self.hooks.domain.switched(level);
            self.level.incumbent = self.level.incumbent.take().and_then(|incumbent| {
                let rank = self.hooks.domain.rank(incumbent.witness(), level.id())?;
                let value = self.hooks.domain.value(&rank);
                Some(state::Incumbent::new(
                    incumbent.into_solution(),
                    rank,
                    value,
                ))
            });
        }

        /// Appends a held objective limit from a finished level and clears stale steering points.
        pub fn hold(&mut self, hold: hold::Hold) {
            self.level.held.push(hold);
            self.attribution.guided = None;
        }

        /// Drops the incumbent if it violates any held limit outside `exempt`.
        pub fn release(&mut self, exempt: &[level::Id]) {
            let outside = self.level.incumbent.as_ref().is_some_and(|incumbent| {
                self.level.held.iter().any(|hold| {
                    !exempt.contains(&hold.level()) && !self.holds(incumbent.witness(), hold)
                })
            });
            if !outside {
                return;
            }

            self.level.incumbent = None;
            self.attribution.found_by = None;
            self.level.ties = state::Ties::Unresolved;
        }

        fn owned(&self) -> bool {
            self.hooks
                .own
                .is_none_or(|own| own(self.attribution.running))
        }

        fn fix(&mut self, change: change::Change, validity: validity::Validity) {
            if !self.owned() {
                return;
            }
            self.level.fixings.push(change, validity);
            self.hooks.domain.fixed(self.level.view.id(), change);
        }

        fn within(&self, witness: &D::Witness) -> bool {
            self.level.held.iter().all(|hold| self.holds(witness, hold))
        }

        fn holds(&self, witness: &D::Witness, hold: &hold::Hold) -> bool {
            self.hooks
                .domain
                .rank(witness, hold.level())
                .is_some_and(|held| self.hooks.domain.value(&held) <= hold.limit())
        }
    }

    impl<D: state::Domain> shared::Shared for state::MipState<D> {
        type Witness = D::Witness;

        fn offer(&mut self, solution: solution::Solution<D::Witness>) -> shared::Offered {
            state::MipState::offer(self, solution)
        }

        fn raise(&mut self, bound: proof::Proven) -> shared::Raised {
            state::MipState::raise(self, bound)
        }

        fn fix(&mut self, change: change::Change, validity: validity::Validity) {
            state::MipState::fix(self, change, validity);
        }

        fn incumbent(&self) -> Option<&solution::Solution<D::Witness>> {
            state::MipState::incumbent(self).map(state::Incumbent::solution)
        }

        fn bound(&self) -> Option<proof::Proven> {
            state::MipState::bound(self)
        }

        fn held(&self) -> &[hold::Hold] {
            &self.level.held
        }

        fn open(&self) -> bool {
            matches!(self.reading().closed(), state::Closure::Open { .. })
        }

        fn level(&self) -> level::View {
            self.level.view
        }

        fn job(&self) -> Option<&job::Job> {
            self.hooks.job.as_ref()
        }

        fn start_failed(&self) -> bool {
            self.level.started
                == Some(state::StartMark {
                    level: self.level.view.id(),
                    holds: self.level.held.len(),
                })
        }

        fn share(&self) -> Option<work::Units> {
            state::MipState::share(self)
        }

        fn beyond(&self) -> Option<work::Units> {
            state::MipState::beyond(self)
        }

        fn fixings(&self) -> fixing::View<'_> {
            self.level.fixings.view()
        }

        fn record(&mut self) -> &mut dyn record::Recorder {
            &mut self.hooks.domain
        }

        fn counters(&self) -> &record::Counters {
            self.hooks.domain.counters()
        }

        fn resolve(&mut self) {
            state::MipState::resolve(self);
        }
    }
}

use std::fmt;

use milp_core::certificate::proof;
use milp_core::control::{job, schedule, work};
use milp_core::model::{level, value};
use milp_core::space::{change, fixing, hold, record, solution, validity};

use crate::member;

/// Shared per-component solve state read and updated by every portfolio member and pass.
///
/// Implements [`milp_core::space::shared::Shared`]. Witnesses enter only when ranked and within every
/// held limit; bounds enter only when proven. All state transitions and tie-search cutoffs depend
/// solely on deterministic work spent.
pub struct MipState<D: Domain> {
    hooks: StateHooks<D>,
    level: LevelState<D>,
    work: WorkMeter,
    attribution: Attribution<D::Method>,
}

/// Domain callbacks and tracing hooks for one component's [`MipState`].
pub trait Domain: record::Recorder {
    /// Domain-specific feasible witness carried inside incumbents.
    type Witness;
    /// Total order ranking witnesses at a level (smaller is better).
    type Rank: Ord;
    /// Identifier tagging which method or pass produced a solution or bound.
    type Method: Copy + fmt::Debug;

    /// Ranks `witness` at `level`, returning `None` if it has no value there.
    fn rank(&self, witness: &Self::Witness, level: level::Id) -> Option<Self::Rank>;

    /// Extracts the exact objective value from a witness's `rank`.
    fn value(&self, rank: &Self::Rank) -> value::Value;

    /// Returns the deterministic counters read back by methods.
    fn counters(&self) -> &record::Counters;

    /// Notifies the domain that the active level switched to `level`.
    fn switched(&mut self, level: level::View);

    /// Notifies the domain that `by` improved the incumbent at `level` to `value`.
    fn found(&mut self, by: Self::Method, level: level::Id, value: value::Value);

    /// Notifies the domain that the proven bound at `level` improved to `bound`.
    fn proved(&mut self, level: level::Id, bound: proof::Proven);

    /// Notifies the domain that a column bound `change` was fixed at `level`.
    fn fixed(&mut self, level: level::Id, change: change::Change);

    /// Optional hook called when the portfolio switches the actively advancing method to `by`.
    fn advancing(&mut self, _by: Self::Method) {}
}

/// Best verified witness so far together with its rank at the running level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Incumbent<W, R> {
    solution: solution::Solution<W>,
    rank: R,
}

impl<W, R> Incumbent<W, R> {
    /// Builds an incumbent from an offered `solution`, re-tagging its level rank with `value`.
    pub fn new(solution: solution::Solution<W>, rank: R, value: value::Value) -> Incumbent<W, R> {
        let read = solution::Rank::new(vec![value], Vec::new());
        let (point, proof) = solution.into_parts();

        Incumbent {
            solution: solution::Solution::new(
                point,
                read.clone(),
                proof::Accepted::new(proof.into_witness(), read),
            ),
            rank,
        }
    }

    /// Returns the underlying domain witness.
    pub fn witness(&self) -> &W {
        self.solution.proof().witness()
    }

    /// Returns the witness's rank at the running level.
    pub fn rank(&self) -> &R {
        &self.rank
    }

    /// Returns the wrapped [`solution::Solution`].
    pub fn solution(&self) -> &solution::Solution<W> {
        &self.solution
    }

    pub(crate) fn into_solution(self) -> solution::Solution<W> {
        self.solution
    }
}

/// Floating-point steering point published by one member for sibling members at the running level.
///
/// Steering points only influence heuristic ordering and choices; exactness is unaffected.
#[derive(Clone, Debug, PartialEq)]
pub struct Guided {
    steer: member::Steer,
    seen: usize,
    publication: u64,
}

impl Guided {
    /// Creates a published steering point tagged with the fixing count `seen` and sequence
    /// `publication`.
    pub fn new(steer: member::Steer, seen: usize, publication: u64) -> Guided {
        Guided {
            steer,
            seen,
            publication,
        }
    }

    /// Returns the published steering vector.
    pub fn steer(&self) -> &member::Steer {
        &self.steer
    }

    /// Returns how many shared fixings were in force when this point was taken.
    pub fn seen(&self) -> usize {
        self.seen
    }

    /// Returns the monotonically increasing publication counter.
    pub fn publication(&self) -> u64 {
        self.publication
    }
}

/// Snapshot of a level's primal/dual progress used by the portfolio and members.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    value: Option<value::Value>,
    bound: Option<proof::Proven>,
    position: level::Position,
    ties: Ties,
}

impl Reading {
    /// Creates a reading from the incumbent value, proven bound, level position, and tie status.
    pub fn new(
        value: Option<value::Value>,
        bound: Option<proof::Proven>,
        position: level::Position,
        ties: Ties,
    ) -> Reading {
        Reading {
            value,
            bound,
            position,
            ties,
        }
    }

    /// Returns whether the level is currently in its last-level tie-break phase.
    pub fn standing(&self) -> schedule::Standing {
        match self.closed() {
            Closure::Tied => schedule::Standing::Tied,
            Closure::Open { .. } | Closure::Closed => schedule::Standing::Open,
        }
    }

    /// Returns whether the level is open, tied on the last level, or closed.
    pub fn closed(&self) -> Closure {
        match (self.bound, self.value) {
            (Some(proof::Proven::Infeasible), _) => Closure::Closed,
            (Some(proof::Proven::Bound(bound)), Some(value)) if bound >= value => {
                match (self.position, self.ties) {
                    (level::Position::Last, Ties::Unresolved) => Closure::Tied,
                    _ => Closure::Closed,
                }
            }
            // A gap whose fraction leaves i128 is not read: the level is open with no gap.
            (Some(proof::Proven::Bound(bound)), Some(value)) => Closure::Open {
                gap: value.checked_sub(bound),
            },
            _ => Closure::Open { gap: None },
        }
    }

    // Coarse gap snapshot for stall detection: nothing, only an incumbent, only a bound, or
    // the ceiling of its width on the level's grid. Infeasibility closes the level (gap zero).
    pub(crate) fn gap(&self) -> Gap {
        match (self.value, self.bound) {
            (_, Some(proof::Proven::Infeasible)) => Gap::Known(0),
            (Some(value), Some(proof::Proven::Bound(bound))) => {
                Gap::Known(value.saturating_sub(bound).ceil().max(0))
            }
            (Some(_), None) => Gap::Incumbent,
            (None, Some(proof::Proven::Bound(_))) => Gap::Bound,
            (None, None) => Gap::Neither,
        }
    }

    // Whether the gap narrowed strictly between `before` and `after`.
    pub(crate) fn closed_gap(before: Gap, after: Gap) -> bool {
        match (before, after) {
            (Gap::Known(before), Gap::Known(after)) => before > 0 && after.max(0) < before,
            (Gap::Neither | Gap::Incumbent | Gap::Bound, Gap::Known(_)) => true,
            (Gap::Neither, Gap::Incumbent | Gap::Bound) => true,
            _ => false,
        }
    }
}

/// Deterministic accounting for last-level tie-break search after proving the optimal value.
///
/// Tracks only work spent, never remaining budget, preserving strict prefix determinism.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TieSearch {
    allowance: Option<work::Units>,
    proved_at: Option<work::Units>,
}

impl TieSearch {
    /// Creates a tie-search meter with an optional post-proof work `allowance`.
    pub fn new(allowance: Option<work::Units>) -> TieSearch {
        TieSearch {
            allowance,
            proved_at: None,
        }
    }

    /// Returns the configured post-proof work allowance, if bounded.
    pub fn allowance(self) -> Option<work::Units> {
        self.allowance
    }

    /// Returns the component work mark where the optimal value was first observed proven.
    pub fn proved_at(self) -> Option<work::Units> {
        self.proved_at
    }

    /// Returns work spent since the proof mark as of `spent`, or `None` before proof.
    pub fn after(self, spent: work::Units) -> Option<work::Units> {
        self.proved_at.map(|proved_at| spent.less(proved_at))
    }

    // As it stands once a slice ends at `spent` with the level reading `closure`: the proof
    // point is the first such end that reads tied, and it stays.
    pub(crate) fn charged(self, closure: Closure, spent: work::Units) -> TieSearch {
        match (self.proved_at, closure) {
            (None, Closure::Tied) => TieSearch {
                proved_at: Some(spent),
                ..self
            },
            _ => self,
        }
    }

    // Whether the work spent after the proof has reached the allowance.
    pub(crate) fn used(self, spent: work::Units) -> bool {
        match (self.allowance, self.after(spent)) {
            (Some(allowance), Some(after)) => after >= allowance,
            _ => false,
        }
    }
}

/// Whether a level is still open, proven in value with ties unresolved, or fully closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Closure {
    /// Level is not yet closed, carrying the exact primal-dual gap when both sides are known.
    Open {
        /// Exact `value - bound` gap if both exist and fit in `value::Value`.
        gap: Option<value::Value>,
    },
    /// Last-level value is proven optimal, with tie-break search still open.
    Tied,
    /// Level is decided (infeasible, optimal with ties resolved/cut, or earlier level met).
    Closed,
}

/// How post-schedule incumbent replacement updates the last level's dual proof state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Suffix {
    /// Keep the last level's proven bound, prover, and fixings (only the last level was open).
    KeepLast,
    /// Clear the last level's bound, prover, and fixings (an earlier open level's value moved).
    InvalidateLast,
}

/// Tie-break optimality status at the running level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ties {
    /// Incumbent is proven rank-minimal among equal-value solutions.
    Canonical,
    /// Tie order has not yet been proven.
    Unresolved,
    /// Value is proven optimal and tie search stopped at its post-proof allowance.
    Cut,
}

pub(crate) struct StateHooks<D: Domain> {
    pub(crate) domain: D,
    pub(crate) job: Option<job::Job>,
    pub(crate) own: Option<fn(D::Method) -> bool>,
}

pub(crate) struct LevelState<D: Domain> {
    pub(crate) view: level::View,
    pub(crate) incumbent: Option<Incumbent<D::Witness, D::Rank>>,
    pub(crate) bound: Option<proof::Proven>,
    pub(crate) ties: Ties,
    pub(crate) held: Vec<hold::Hold>,
    pub(crate) fixings: Fixings,
    pub(crate) tie_search: TieSearch,
    pub(crate) started: Option<StartMark>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StartMark {
    pub(crate) level: level::Id,
    pub(crate) holds: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct WorkMeter {
    pub(crate) spent: work::Units,
    pub(crate) apart: work::Units,
    pub(crate) past: work::Units,
    pub(crate) share: Option<work::Units>,
    pub(crate) beyond: Option<work::Units>,
}

pub(crate) struct Attribution<M> {
    pub(crate) running: M,
    pub(crate) found_by: Option<M>,
    pub(crate) proved_by: Option<M>,
    pub(crate) guided: Option<Guided>,
}

// Coarse progress snapshot for detecting whether a slice narrowed the level's gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Gap {
    Neither,
    Incumbent,
    Bound,
    Known(i128),
}

// The fixings in the order they were made; those that hold only at a level are dropped when
// the solve moves past it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Fixings {
    entries: Vec<fixing::Fixing>,
}

impl Fixings {
    pub(crate) fn push(&mut self, change: change::Change, validity: validity::Validity) {
        self.entries.push(fixing::Fixing::new(change, validity));
    }

    pub(crate) fn kept(&self, level: level::Id) -> Fixings {
        Fixings {
            entries: self
                .entries
                .iter()
                .copied()
                .filter(|entry| entry.holds(level))
                .collect(),
        }
    }

    pub(crate) fn view(&self) -> fixing::View<'_> {
        fixing::View::new(&self.entries)
    }
}

#[cfg(test)]
mod fixings_tests {
    use milp_core::model::{column, level, problem};
    use milp_core::space::{change, validity};
    use milp_simplex::bound;

    use crate::state;

    fn change(slot: u32) -> change::Change {
        change::Change::new(column::Id::new(slot), bound::Side::Upper, 0)
    }

    fn at(slot: u32) -> validity::Validity {
        level::View::new(level::Id::new(slot), level::Position::Earlier).at_cutoff()
    }

    #[test]
    fn a_step_keeps_its_own_fixings_and_the_global_ones() {
        let second = level::Id::new(1);
        let mut fixings = state::Fixings::default();
        fixings.push(change(0), at(0));
        fixings.push(change(1), problem::MipProblem::default().validity());
        fixings.push(change(2), at(1));

        let kept = fixings.kept(second);

        assert_eq!(kept.view().len(), 2);
        assert_eq!(
            kept.view().since(0).collect::<Vec<_>>(),
            vec![change(1), change(2)]
        );
        assert_eq!(kept.view().since(1).collect::<Vec<_>>(), vec![change(2)]);
    }
}

#[cfg(test)]
mod tests {
    use milp_core::certificate::proof;
    use milp_core::control::{schedule, work};
    use milp_core::model::{level, value};
    use milp_core::space::{point, shared, solution};

    use crate::{member, portfolio, state};

    const SLICE: u64 = 1_000;

    // One method that proves the value 5 in its first slice and then finds a better point of that
    // value in every slice after it, a long tie search.
    fn methods(resolves: Option<usize>) -> Vec<Box<dyn member::Member<tied::Domain>>> {
        vec![Box::new(tied::Tied::new(SLICE, 40, resolves))]
    }

    fn state(position: level::Position) -> state::MipState<tied::Domain> {
        state::MipState::new(
            tied::Domain::default(),
            level::View::new(level::Id::new(0), position),
            0,
        )
    }

    // Each slice's end as `observe` sees it: the work spent, whether the level stood tied, and the
    // incumbent.
    type Seen = Vec<(u64, state::Closure, Option<tied::Point>)>;

    fn run(
        allowance: Option<u64>,
        budget: u64,
        resolves: Option<usize>,
        position: level::Position,
    ) -> (state::MipState<tied::Domain>, Seen) {
        let portfolio =
            portfolio::Portfolio::new(work::Units::new(SLICE), schedule::Settings::default());
        let mut methods = methods(resolves);
        let mut state = state(position);
        state.allow(allowance.map(work::Units::new));
        let mut seen = Vec::new();
        let mut observe = |state: &state::MipState<tied::Domain>, _: portfolio::Given<usize>| {
            seen.push((
                state.spent().get(),
                state.reading().closed(),
                state.incumbent().map(|incumbent| *incumbent.rank()),
            ));
        };
        portfolio
            .run(
                &mut methods,
                &mut state,
                work::Units::new(budget),
                &mut observe,
                None,
            )
            .unwrap();

        (state, seen)
    }

    // With an allowance of k units the level ends at the first slice end at least k past its proof,
    // with the incumbent the run without one had there, its value proven, cut; for 0 that is the proof.
    #[test]
    fn a_cut_returns_the_full_run_at_the_first_slice_end_past_the_allowance() {
        let (full, seen) = run(None, 1_000_000, None, level::Position::Last);
        assert_eq!(full.tie_search().proved_at(), Some(work::Units::new(SLICE)));
        assert_eq!(full.ties(), state::Ties::Unresolved);
        let proved = seen
            .iter()
            .find(|(_, closure, _)| *closure == state::Closure::Tied)
            .map(|(spent, _, _)| *spent)
            .unwrap();

        for grains in [0, 1, 4] {
            let allowance = grains * SLICE;
            let (cut, mine) = run(Some(allowance), 1_000_000, None, level::Position::Last);
            let at = seen
                .iter()
                .position(|(spent, _, _)| *spent >= proved + allowance)
                .unwrap();

            assert_eq!(cut.ties(), state::Ties::Cut, "{grains}");
            assert_eq!(cut.reading().closed(), state::Closure::Closed, "{grains}");
            let (spent, _, incumbent) = seen.get(at).unwrap();
            assert_eq!(cut.spent().get(), *spent, "{grains}");
            assert_eq!(
                cut.incumbent().map(|incumbent| *incumbent.rank()),
                *incumbent
            );
            assert_eq!(cut.bound(), full.bound());
            assert_eq!(mine.get(..at), seen.get(..at), "{grains}");
            assert_eq!(mine.len(), at + 1, "{grains}");
            assert_eq!(
                cut.tie_search().after(cut.spent()),
                Some(work::Units::new(allowance))
            );
        }
    }

    // Without an allowance the level runs to its budget and its ties stay open, slice for slice as a
    // state never given one.
    #[test]
    fn no_allowance_runs_to_the_budget_as_before() {
        let budget = 9_500;
        let (full, seen) = run(None, budget, None, level::Position::Last);
        let portfolio =
            portfolio::Portfolio::new(work::Units::new(SLICE), schedule::Settings::default());
        let mut methods = methods(None);
        let mut plain = state(level::Position::Last);
        let mut before = Vec::new();
        portfolio
            .run(
                &mut methods,
                &mut plain,
                work::Units::new(budget),
                &mut |state: &state::MipState<tied::Domain>, _: portfolio::Given<usize>| {
                    before.push((
                        state.spent().get(),
                        state.reading().closed(),
                        state.incumbent().map(|incumbent| *incumbent.rank()),
                    ));
                },
                None,
            )
            .unwrap();

        assert_eq!(seen, before);
        assert_eq!(full.ties(), state::Ties::Unresolved);
        assert_eq!(full.spent(), work::Units::new(10_000));
    }

    // A search that proves its incumbent the rank-minimal one before the allowance ends is canonical,
    // and one cut where its budget ends too reads cut.
    #[test]
    fn a_resolved_search_stays_canonical_and_a_cut_at_the_budget_reads_cut() {
        let (resolved, _) = run(Some(10 * SLICE), 1_000_000, Some(3), level::Position::Last);
        assert_eq!(resolved.ties(), state::Ties::Canonical);
        assert_eq!(resolved.spent(), work::Units::new(4 * SLICE));

        let (both, _) = run(Some(3 * SLICE), 4 * SLICE, None, level::Position::Last);
        assert_eq!(both.ties(), state::Ties::Cut);
        assert_eq!(both.spent(), work::Units::new(4 * SLICE));
    }

    // An earlier level never stands tied, so it never records a proof point or a cut, and `switch`
    // clears both the allowance and the proof point.
    #[test]
    fn an_earlier_level_is_never_cut_and_switch_clears_the_tie_search() {
        let (earlier, _) = run(Some(0), 6 * SLICE, None, level::Position::Earlier);
        assert_eq!(earlier.tie_search().proved_at(), None);
        assert_eq!(earlier.ties(), state::Ties::Unresolved);
        assert_eq!(earlier.spent(), work::Units::new(SLICE));

        let (mut cut, _) = run(Some(0), 1_000_000, None, level::Position::Last);
        assert_eq!(cut.ties(), state::Ties::Cut);
        cut.switch(level::View::new(level::Id::new(1), level::Position::Last));
        assert_eq!(cut.tie_search(), state::TieSearch::new(None));
        assert_eq!(cut.ties(), state::Ties::Unresolved);
    }

    // A witness offered at a point.
    fn offered(witness: tied::Point, values: Vec<i64>) -> solution::Solution<tied::Point> {
        let rank = solution::Rank::new(Vec::<i128>::new(), Vec::new());

        solution::Solution::new(
            point::Point::new(values),
            rank.clone(),
            proof::Accepted::new(witness, rank),
        )
    }

    // The incumbent keeps the point it was offered at: an offer the state turns away leaves it, a
    // move to the next level carries it over with the incumbent ranked anew, and a better offer
    // brings its own.
    #[test]
    fn the_incumbent_keeps_the_point_it_was_offered_at() {
        let mut state = state(level::Position::Earlier);
        let point = |state: &state::MipState<tied::Domain>| {
            state
                .incumbent()
                .map(|incumbent| incumbent.solution().point().clone())
        };
        assert_eq!(point(&state), None);

        state.offer(offered((7, 0), vec![1, 2, 3]));
        assert_eq!(point(&state), Some(point::Point::new(vec![1, 2, 3])));
        state.offer(offered((9, 0), vec![9, 9, 9]));
        assert_eq!(point(&state), Some(point::Point::new(vec![1, 2, 3])));

        state.switch(level::View::new(level::Id::new(1), level::Position::Last));
        assert_eq!(point(&state), Some(point::Point::new(vec![1, 2, 3])));
        assert_eq!(state.value(), Some(value::Value::from(7)));
        assert_eq!(
            state.incumbent().map(|incumbent| *incumbent.witness()),
            Some((7, 0))
        );

        state.offer(offered((5, 0), vec![4, 4, 4]));
        assert_eq!(point(&state), Some(point::Point::new(vec![4, 4, 4])));
        assert_eq!(state.value(), Some(value::Value::from(5)));
    }

    // A point's worth is the value an offer of it would be ranked at, whatever the incumbent, none
    // past a held limit, and reading it changes nothing.
    #[test]
    fn a_points_worth_is_its_offered_value_and_none_past_a_held_limit() {
        let mut state = state(level::Position::Earlier);
        assert_eq!(state.worth(&(7, 0)), Some(value::Value::from(7)));
        assert_eq!(state.incumbent().map(|incumbent| *incumbent.rank()), None);

        state.offer(offered((5, 0), vec![1]));
        assert_eq!(state.worth(&(7, 0)), Some(value::Value::from(7)));
        assert_eq!(state.value(), Some(value::Value::from(5)));

        state.hold(milp_core::space::hold::Hold::new(
            level::Id::new(0),
            value::Value::from(6),
        ));
        assert_eq!(state.worth(&(7, 0)), None);
        assert_eq!(state.worth(&(6, 0)), Some(value::Value::from(6)));
        assert_eq!(state.value(), Some(value::Value::from(5)));
    }

    // The level's share is what the caller gave the state after `switch`, read through the shared
    // state as the members read it, and none before one is given or after the next `switch`.
    #[test]
    fn a_levels_share_is_read_as_given_and_cleared_by_switch() {
        let mut state = state(level::Position::Earlier);
        let read = |state: &state::MipState<tied::Domain>| shared::Shared::share(state);
        assert_eq!(read(&state), None);

        state.portion(Some(work::Units::new(3 * SLICE)));
        assert_eq!(read(&state), Some(work::Units::new(3 * SLICE)));
        state.charge(work::Units::new(SLICE));
        assert_eq!(state.share(), Some(work::Units::new(3 * SLICE)));

        state.switch(level::View::new(level::Id::new(1), level::Position::Last));
        assert_eq!(read(&state), None);
    }

    // Replacing the incumbent after the level loop derives rank and value from the domain, truncates
    // stale holds, clears guide and tie-search state, resets ties to Unresolved, and under
    // `Suffix::InvalidateLast` also clears the last level's bound, prover and fixings.
    #[test]
    fn replace_incumbent_resets_ties_and_invalidates_stale_state() {
        let (mut resolved, _) = run(Some(10 * SLICE), 1_000_000, Some(3), level::Position::Last);
        resolved.hold(milp_core::space::hold::Hold::new(
            level::Id::new(0),
            value::Value::from(10),
        ));
        resolved.hold(milp_core::space::hold::Hold::new(
            level::Id::new(1),
            value::Value::from(5),
        ));
        shared::Shared::fix(
            &mut resolved,
            milp_core::space::change::Change::new(
                milp_core::model::column::Id::new(0),
                milp_simplex::bound::Side::Lower,
                1,
            ),
            milp_core::space::validity::Validity::below(milp_core::space::node::NodeId::new(0, 1))
                .unscoped(),
        );
        assert_eq!(resolved.ties(), state::Ties::Canonical);
        assert!(resolved.bound().is_some());
        assert!(resolved.proved_by().is_some());
        resolved.advancing(7);
        let outcome =
            resolved.replace_incumbent(offered((4, 1), vec![9]), 1, state::Suffix::InvalidateLast);
        assert_eq!(outcome, milp_core::space::shared::Offered::Improved);
        assert_eq!(resolved.ties(), state::Ties::Unresolved);
        assert_eq!(resolved.tie_search(), state::TieSearch::new(None));
        assert!(resolved.guided().is_none());
        assert_eq!(resolved.held().len(), 1);
        assert_eq!(resolved.bound(), None);
        assert_eq!(resolved.proved_by(), None);
        assert!(shared::Shared::fixings(&resolved).fixings().is_empty());
        assert_eq!(resolved.value(), Some(value::Value::from(4)));
        assert_eq!(resolved.found_by(), Some(7));

        let (mut cut, _) = run(Some(0), 1_000_000, None, level::Position::Last);
        let kept_bound = cut.bound();
        let kept_prover = cut.proved_by();
        cut.hold(milp_core::space::hold::Hold::new(
            level::Id::new(0),
            value::Value::from(10),
        ));
        cut.hold(milp_core::space::hold::Hold::new(
            level::Id::new(1),
            value::Value::from(5),
        ));
        assert_eq!(cut.ties(), state::Ties::Cut);
        cut.advancing(8);
        let outcome = cut.replace_incumbent(offered((3, 0), vec![8]), 1, state::Suffix::KeepLast);
        assert_eq!(outcome, milp_core::space::shared::Offered::Improved);
        assert_eq!(cut.ties(), state::Ties::Unresolved);
        assert_eq!(cut.tie_search(), state::TieSearch::new(None));
        assert_eq!(cut.held().len(), 1);
        assert_eq!(cut.bound(), kept_bound);
        assert_eq!(cut.proved_by(), kept_prover);
        assert_eq!(cut.value(), Some(value::Value::from(3)));
        assert_eq!(cut.found_by(), Some(8));
    }

    // Charging post-schedule work increments `spent` and charges the job clock without advancing
    // `tie_search` or flipping an unresolved last level to `Ties::Cut`.
    #[test]
    fn charge_post_does_not_advance_tie_search_or_flip_ties() {
        let mut state = state(level::Position::Last);
        let job = milp_core::control::job::Job::new(milp_core::control::work::Limit::Off, None);
        state.lend(job.clone());
        state.allow(Some(work::Units::new(SLICE)));
        state.offer(offered((5, 0), vec![1]));
        state.raise(milp_core::certificate::proof::Proven::Bound(
            value::Value::from(5),
        ));
        state.charge(work::Units::new(SLICE));
        assert_eq!(state.reading().closed(), state::Closure::Tied);
        assert_eq!(state.ties(), state::Ties::Unresolved);
        assert_eq!(
            state.tie_search().proved_at(),
            Some(work::Units::new(SLICE))
        );

        state.charge_post(work::Units::new(5 * SLICE));
        assert_eq!(state.spent(), work::Units::new(6 * SLICE));
        assert_eq!(job.clock(), work::Units::new(6 * SLICE));
        assert_eq!(state.ties(), state::Ties::Unresolved);
    }

    mod tied {
        use milp_core::certificate::proof;
        use milp_core::control::{tally, work};
        use milp_core::invariant;
        use milp_core::model::{level, value};
        use milp_core::space::{change, method, point, record, solution};

        use crate::{member, state};

        // A point as its value and its place in the tie order, both smaller the better; the value is
        // the same at every level.
        pub(super) type Point = (i128, i128);

        #[derive(Default)]
        pub(super) struct Domain {
            counters: record::Counters,
        }

        impl record::Recorder for Domain {
            fn count(&mut self, _: tally::Tally) {}

            fn time(&mut self, _: record::Span) {}

            fn event(&mut self, _: record::Event) {}
        }

        impl state::Domain for Domain {
            type Witness = Point;
            type Rank = Point;
            type Method = usize;

            fn rank(&self, witness: &Point, _: level::Id) -> Option<Point> {
                Some(*witness)
            }

            fn value(&self, rank: &Point) -> value::Value {
                value::Value::from(rank.0)
            }

            fn counters(&self) -> &record::Counters {
                &self.counters
            }

            fn switched(&mut self, _: level::View) {}

            fn found(&mut self, _: usize, _: level::Id, _: value::Value) {}

            fn proved(&mut self, _: level::Id, _: proof::Proven) {}

            fn fixed(&mut self, _: level::Id, _: change::Change) {}
        }

        // A method that spends `spent` a slice: its first offers a point of value 5 and proves the
        // bound 5, every later one offers a point of value 5 one place better in the tie order, and
        // at slice `resolves` it proves its incumbent the rank-minimal one. It finishes after `slices`.
        pub(super) struct Tied {
            spent: u64,
            slices: usize,
            resolves: Option<usize>,
            next: usize,
        }

        impl Tied {
            pub(super) fn new(spent: u64, slices: usize, resolves: Option<usize>) -> Tied {
                Tied {
                    spent,
                    slices,
                    resolves,
                    next: 0,
                }
            }
        }

        impl member::Member<Domain> for Tied {
            fn name(&self) -> usize {
                0
            }

            fn setup(&self) -> member::Setup {
                member::Setup::Never
            }

            fn applicability(&self, _: level::Id) -> method::Applicability {
                method::Applicability::Exact
            }

            fn advance(
                &mut self,
                state: &mut state::MipState<Domain>,
                _: work::Units,
            ) -> Result<method::Progress, invariant::Error> {
                let slice = self.next;
                self.next += 1;
                state.offer(solution((5, 100 - slice as i128)));
                if slice == 0 {
                    state.raise(proof::Proven::Bound(value::Value::from(5)));
                }
                if self.resolves == Some(slice) {
                    state.resolve();
                }
                let spent = work::Units::new(self.spent);
                let apart = work::Units::new(0);

                Ok(match self.next >= self.slices {
                    true => method::Progress::Finished { spent, apart },
                    false => method::Progress::Working {
                        spent,
                        apart,
                        setup: work::Units::new(0),
                    },
                })
            }
        }

        // A witness as a method offers it, with no point: these tests read only what the state keeps.
        pub(super) fn solution<W>(witness: W) -> solution::Solution<W> {
            let rank = solution::Rank::new(Vec::<i128>::new(), Vec::new());

            solution::Solution::new(
                point::Point::new(Vec::new()),
                rank.clone(),
                proof::Accepted::new(witness, rank),
            )
        }
    }
}
