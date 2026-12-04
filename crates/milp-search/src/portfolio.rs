//! Sequential fixed-order portfolio runner (`Portfolio`), resumable [`run::Run`], post-opening
//! hook [`Opened`], slice event [`Given`], and termination outcomes ([`Ended`], [`Turned`]).
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization through atomic task computation. US Patent Application US 2012/0311604 A1 (granted as US 8,601,486 B2).

pub mod preset;

pub mod run {
    //! Resumable per-level sequential portfolio run (`Run`).

    use milp_core::control::{self, job, schedule, tally, work};
    use milp_core::invariant;
    use milp_core::model::level;
    use milp_core::space::{method, record, shared};

    use crate::{member, portfolio, state};

    /// Resumable sequential portfolio run for one level on one component.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Run {
        portfolio: portfolio::Portfolio,
        members: MemberCursor,
        meter: RunMeter,
        hook: portfolio::Hook,
    }

    impl Run {
        pub(crate) fn new(
            portfolio: portfolio::Portfolio,
            start: work::Units,
            applicable: Vec<usize>,
        ) -> Run {
            let active = applicable.clone();

            Run {
                portfolio,
                members: MemberCursor {
                    applicable,
                    active,
                    opened: 0,
                    opening: OpeningSetup::Opened,
                },
                meter: RunMeter {
                    start,
                    apart: work::Units::new(0),
                    closing: work::Units::new(0),
                    passed: work::Units::new(0),
                    hooked: work::Units::new(0),
                },
                hook: portfolio::Hook::Due,
            }
        }

        /// Returns the fixed-order positions of methods applicable at the running level.
        pub fn applicable(&self) -> &[usize] {
            &self.members.applicable
        }

        /// Returns the fixed-order positions of methods still active in this run.
        pub fn active(&self) -> Vec<usize> {
            self.members.active.clone()
        }

        /// Advances slices until the level's run ends or (when `turn` is `Some`) the work spent in
        /// this turn reaches `turn`.
        ///
        /// Closes every member before returning when the run ends without a job stop.
        pub fn turn<D: state::Domain>(
            &mut self,
            methods: &mut [Box<dyn member::Member<D> + '_>],
            state: &mut state::MipState<D>,
            budget: work::Units,
            turn: Option<work::Units>,
            observe: &mut dyn FnMut(&state::MipState<D>, portfolio::Given<D::Method>),
            opened: Option<&mut dyn portfolio::Opened<D>>,
        ) -> Result<portfolio::Turned, invariant::Error> {
            let turned = self.slices(methods, state, budget, turn, observe, opened)?;
            // A run the job stopped returns without closing its members: what they wrote is proven
            // as it stands, and closing would do work past the stop.
            if let portfolio::Turned::Ended(ended) = turned
                && !ended.stopped()
            {
                Run::close(methods, state)?;
            }

            Ok(turned)
        }

        /// Closes every member in fixed order once a level's run ends, charging any closing work.
        pub fn close<D: state::Domain>(
            methods: &mut [Box<dyn member::Member<D> + '_>],
            state: &mut state::MipState<D>,
        ) -> Result<(), invariant::Error> {
            for method in methods.iter_mut() {
                if Run::halted(state, control::Point::Close).is_some() {
                    break;
                }
                let closed = method.close(state)?;
                if closed.get() > 0 {
                    state.charge(closed);
                }
            }

            Ok(())
        }

        fn slices<D: state::Domain>(
            &mut self,
            methods: &mut [Box<dyn member::Member<D> + '_>],
            state: &mut state::MipState<D>,
            budget: work::Units,
            turn: Option<work::Units>,
            observe: &mut dyn FnMut(&state::MipState<D>, portfolio::Given<D::Method>),
            opened: Option<&mut dyn portfolio::Opened<D>>,
        ) -> Result<portfolio::Turned, invariant::Error> {
            if let Some(ended) = Run::halted(state, control::Point::Level) {
                return Ok(portfolio::Turned::Ended(ended));
            }
            if state.reading().closed() == state::Closure::Closed {
                return Ok(portfolio::Turned::Ended(portfolio::Ended::Budget));
            }
            let began = state.spent();
            let set = self.meter.apart;
            let level = shared::Shared::level(state).id();
            let paused = |state: &state::MipState<D>| {
                turn.is_some_and(|turn| state.spent().less(began) >= turn)
            };

            // Opening pass: each applicable method gets one opening slice in fixed order.
            while let Some(position) = self.members.applicable.get(self.members.opened).copied() {
                self.members.opened = self.members.opened.saturating_add(1);
                if state.reading().closed() == state::Closure::Closed {
                    return Ok(portfolio::Turned::Ended(portfolio::Ended::Budget));
                }
                let Some(method) = methods.get(position) else {
                    self.leave(position);
                    continue;
                };
                let exact = method.applicability(level) == method::Applicability::Exact;
                let charge = match method.setup() {
                    _ if state.reading().standing() == schedule::Standing::Tied && !exact => {
                        continue;
                    }
                    _ if method.waits(state) => continue,
                    _ if self.used(state, began, set) < budget => schedule::Charge::Shared,
                    member::Setup::Charged => schedule::Charge::Setup,
                    member::Setup::Never => {
                        self.members.opening = OpeningSetup::Skipped;
                        continue;
                    }
                };
                if let Some(ended) = self.give(
                    methods,
                    state,
                    position,
                    charge,
                    self.portfolio.slice,
                    observe,
                )? {
                    return Ok(portfolio::Turned::Ended(ended));
                }
                if paused(state) {
                    return Ok(portfolio::Turned::Paused);
                }
            }

            // The caller's one call after the opening pass, made once the pass is over so a turn that
            // paused inside the pass makes it at the start of its next, skipped only if an opening
            // `Setup::Never` member was already skipped for exhausted budget.
            let has_opened = opened.is_some();
            if self.hook == portfolio::Hook::Due
                && self.members.opening == OpeningSetup::Opened
                && let Some(opened) = opened
            {
                if let Some(ended) = Run::halted(state, control::Point::Heuristic) {
                    return Ok(portfolio::Turned::Ended(ended));
                }
                self.hook = portfolio::Hook::Called;
                let before = state.spent();
                let left = budget.less(self.used(state, began, set));
                opened.opened(methods, self, state, left)?;
                let spent = state.spent().less(before);
                self.meter.hooked = self.meter.hooked.add(spent);
                if let Some(ended) = Run::halted(state, control::Point::Level) {
                    return Ok(portfolio::Turned::Ended(ended));
                }
                if spent.get() > 0 && paused(state) {
                    return Ok(portfolio::Turned::Paused);
                }
            }

            // Sequential fixed-order execution: advance the first eligible active member in slice-sized
            // steps until it finishes, waits, or the level closes, stalls, or exhausts its budget.
            loop {
                let total = state.spent().less(self.meter.start).less(self.meter.hooked);
                if state.reading().closed() == state::Closure::Closed
                    || (shared::Shared::level(state).position() == level::Position::Earlier
                        && self
                            .portfolio
                            .settings
                            .stall
                            .stalled(total.less(self.meter.apart), self.meter.closing))
                {
                    return Ok(portfolio::Turned::Ended(portfolio::Ended::Budget));
                }
                if self.used(state, began, set) >= budget {
                    let hook_pending = has_opened && self.hook == portfolio::Hook::Due;
                    let ended = match (turn, hook_pending) {
                        (None, false) => self.run_on(methods, state, observe)?,
                        (Some(_), _) | (None, true) => None,
                    };

                    return Ok(portfolio::Turned::Ended(
                        ended.unwrap_or(portfolio::Ended::Budget),
                    ));
                }
                let tied = state.reading().standing() == schedule::Standing::Tied;
                let Some(position) = self.next_active(methods, state, level, tied) else {
                    return Ok(portfolio::Turned::Ended(portfolio::Ended::Budget));
                };

                if let Some(ended) = self.give(
                    methods,
                    state,
                    position,
                    schedule::Charge::Shared,
                    self.portfolio.slice,
                    observe,
                )? {
                    return Ok(portfolio::Turned::Ended(ended));
                }
                if paused(state) {
                    return Ok(portfolio::Turned::Paused);
                }
            }
        }

        fn next_active<D: state::Domain>(
            &self,
            methods: &[Box<dyn member::Member<D> + '_>],
            state: &state::MipState<D>,
            level: level::Id,
            tied: bool,
        ) -> Option<usize> {
            self.members.active.iter().copied().find(|&position| {
                let Some(method) = methods.get(position) else {
                    return false;
                };
                if tied && method.applicability(level) != method::Applicability::Exact {
                    return false;
                }
                !method.waits(state)
            })
        }

        fn leave(&mut self, position: usize) {
            self.members.active.retain(|&active| active != position);
        }

        fn run_on<D: state::Domain>(
            &mut self,
            methods: &mut [Box<dyn member::Member<D> + '_>],
            state: &mut state::MipState<D>,
            observe: &mut dyn FnMut(&state::MipState<D>, portfolio::Given<D::Method>),
        ) -> Result<Option<portfolio::Ended>, invariant::Error> {
            let gate = self.portfolio.settings.run_on;
            let positions = self.members.active.clone();
            for position in positions {
                if state.reading().closed() == state::Closure::Closed || self.quiet(gate, state) {
                    return Ok(None);
                }
                let Some(room) = methods
                    .get(position)
                    .and_then(|method| method.runs_on(state))
                    .filter(|room| *room >= self.portfolio.slice)
                else {
                    continue;
                };
                let running = portfolio::RunningOn::begin(position, room, state);
                let mut ended = None;
                while let Some(size) = running.next(state, self.portfolio.slice) {
                    if state.reading().closed() == state::Closure::Closed
                        || !self.members.active.contains(&position)
                        || self.quiet(gate, state)
                    {
                        break;
                    }
                    ended = self.give(
                        methods,
                        state,
                        position,
                        schedule::Charge::Shared,
                        size,
                        observe,
                    )?;
                    if ended.is_some() {
                        break;
                    }
                }
                let settled = running.settle(state);
                self.meter.apart = self.meter.apart.add(settled);
                self.meter.passed = self.meter.passed.add(settled);
                if ended.is_some() {
                    return Ok(ended);
                }
            }

            Ok(None)
        }

        fn quiet<D: state::Domain>(
            &self,
            gate: schedule::Stall,
            state: &state::MipState<D>,
        ) -> bool {
            gate != schedule::Stall::Off && gate.stalled(self.worked(state), self.meter.closing)
        }

        fn worked<D: state::Domain>(&self, state: &state::MipState<D>) -> work::Units {
            state
                .spent()
                .less(self.meter.start)
                .less(self.meter.hooked)
                .less(self.meter.apart.less(self.meter.passed))
        }

        fn used<D: state::Domain>(
            &self,
            state: &state::MipState<D>,
            began: work::Units,
            set: work::Units,
        ) -> work::Units {
            state.spent().less(began).less(self.meter.apart.less(set))
        }

        fn halted<D: state::Domain>(
            state: &state::MipState<D>,
            point: control::Point,
        ) -> Option<portfolio::Ended> {
            match state.job()?.at(point) {
                job::Verdict::Go => None,
                job::Verdict::Stop(cause) => Some(portfolio::Ended::of(cause)),
            }
        }

        fn give<D: state::Domain>(
            &mut self,
            methods: &mut [Box<dyn member::Member<D> + '_>],
            state: &mut state::MipState<D>,
            position: usize,
            charge: schedule::Charge,
            size: work::Units,
            observe: &mut dyn FnMut(&state::MipState<D>, portfolio::Given<D::Method>),
        ) -> Result<Option<portfolio::Ended>, invariant::Error> {
            let count = methods.len();
            let Some(method) = methods.get_mut(position) else {
                self.leave(position);
                return Ok(None);
            };
            let before = state.reading().gap();
            let level = shared::Shared::level(state).id();
            let (applicability, standing, active) = (
                method.applicability(level),
                state.reading().standing(),
                self.members.active.len(),
            );

            state.advancing(method.name());
            let span = tracing::info_span!(
                "slice",
                method = ?method.name(),
                position,
                spent = tracing::field::Empty,
                settled = tracing::field::Empty,
            );
            let progress = span.in_scope(|| method.advance(state, size))?;
            let narrowed = state::Reading::closed_gap(before, state.reading().gap());
            let (spent, apart, ended) = match progress {
                method::Progress::Working { spent, apart, .. } => (spent, apart, None),
                method::Progress::Finished { spent, apart } => {
                    if charge == schedule::Charge::Setup {
                        record::Recorder::count(state.domain_mut(), tally::Tally::charged(spent));
                    }
                    self.leave(position);
                    (spent, apart, None)
                }
                method::Progress::Stopped {
                    spent,
                    apart,
                    cause,
                } => (spent, apart, Some(portfolio::Ended::of(cause))),
            };
            state.charge(spent);
            let ended = ended.or_else(|| Run::halted(state, control::Point::Level));
            state.set_aside(apart);
            self.meter.apart = self.meter.apart.add(apart);
            if narrowed {
                self.meter.closing = self.worked(state);
            }
            span.record("spent", spent.get());
            observe(
                state,
                portfolio::Given {
                    position,
                    methods: count,
                    name: method.name(),
                    applicability,
                    standing,
                    active,
                    spent,
                },
            );

            Ok(ended)
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum OpeningSetup {
        Opened,
        Skipped,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct MemberCursor {
        applicable: Vec<usize>,
        active: Vec<usize>,
        opened: usize,
        opening: OpeningSetup,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct RunMeter {
        start: work::Units,
        apart: work::Units,
        closing: work::Units,
        passed: work::Units,
        hooked: work::Units,
    }
}

use milp_core::control::{job, schedule as core_schedule, stop, tally, work};
use milp_core::invariant;
use milp_core::space::{method as core_method, record, shared};

use crate::{member, state};

/// Runs one level on one component sequentially in the fixed order of applicable methods.
///
/// Each applicable method receives an opening slice in fixed order, followed once by the
/// optional [`Opened`] hook, after which active methods advance in slice-sized steps until the
/// level closes, stalls, exhausts its budget, or pauses at a turn boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Portfolio {
    slice: work::Units,
    settings: core_schedule::Settings,
}

impl Portfolio {
    /// Creates a sequential portfolio runner with the given slice size and schedule settings.
    pub fn new(slice: work::Units, settings: core_schedule::Settings) -> Portfolio {
        Portfolio { slice, settings }
    }

    /// Runs one level to completion or `budget`, reporting every slice to `observe` and invoking
    /// `opened` once after the opening pass.
    pub fn run<D: state::Domain>(
        &self,
        methods: &mut [Box<dyn member::Member<D> + '_>],
        state: &mut state::MipState<D>,
        budget: work::Units,
        observe: &mut dyn FnMut(&state::MipState<D>, Given<D::Method>),
        opened: Option<&mut dyn Opened<D>>,
    ) -> Result<Ended, invariant::Error> {
        let start = state.spent();
        let span = tracing::info_span!(
            "component",
            level = shared::Shared::level(state).id().get(),
            budget = budget.get(),
            work = tracing::field::Empty,
        );
        let ended = span.in_scope(|| {
            let mut run = self.open(methods, state)?;
            match run.turn(methods, state, budget, None, observe, opened)? {
                Turned::Ended(ended) => Ok(ended),
                Turned::Paused => Err(invariant::Error::new(&"portfolio::run")),
            }
        });
        span.record("work", state.spent().less(start).get());

        ended
    }

    /// Opens the running level on each member in fixed order and returns a resumable [`run::Run`]
    /// holding the applicable member positions.
    pub fn open<D: state::Domain>(
        &self,
        methods: &mut [Box<dyn member::Member<D> + '_>],
        state: &mut state::MipState<D>,
    ) -> Result<run::Run, invariant::Error> {
        if state.reading().closed() == state::Closure::Closed
            || shared::Shared::job(state)
                .and_then(job::Job::stopped)
                .is_some()
        {
            return Ok(run::Run::new(*self, state.spent(), Vec::new()));
        }
        for method in methods.iter_mut() {
            if shared::Shared::job(state)
                .and_then(job::Job::stopped)
                .is_some()
            {
                return Ok(run::Run::new(*self, state.spent(), Vec::new()));
            }
            state.advancing(method.name());
            let read = method.open(state)?;
            if read.get() > 0 {
                state.charge(read);
            }
        }
        let level = shared::Shared::level(state).id();
        let applicable: Vec<usize> = methods
            .iter()
            .enumerate()
            .filter_map(|(position, method)| {
                let applicability = method.applicability(level);
                tracing::debug!(
                    method = ?method.name(),
                    level = level.get(),
                    applicability = ?applicability,
                    "applicability"
                );

                match applicability {
                    core_method::Applicability::Blocked(_)
                    | core_method::Applicability::Unsuited => None,
                    core_method::Applicability::Exact | core_method::Applicability::BoundOnly => {
                        Some(position)
                    }
                }
            })
            .collect();

        Ok(run::Run::new(*self, state.spent(), applicable))
    }
}

/// Callback invoked once between the opening pass and sequential continuation of a level run.
pub trait Opened<D: state::Domain> {
    /// Runs once after every applicable member has taken its opening slice, receiving the
    /// remaining budget `left`.
    fn opened(
        &mut self,
        methods: &[Box<dyn member::Member<D> + '_>],
        run: &run::Run,
        state: &mut state::MipState<D>,
        left: work::Units,
    ) -> Result<(), invariant::Error>;
}

/// Event describing one slice executed by a portfolio member.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Given<M> {
    /// Fixed-order index of the member that received the slice.
    pub position: usize,
    /// Total number of members in the roster.
    pub methods: usize,
    /// Method identifier of the member that received the slice.
    pub name: M,
    /// Member applicability at the running level.
    pub applicability: core_method::Applicability,
    /// Level standing (`Open` or `Tied`) when the slice began.
    pub standing: core_schedule::Standing,
    /// Number of active members remaining when the slice began.
    pub active: usize,
    /// Deterministic work spent during the slice.
    pub spent: work::Units,
}

/// Reason a component's level run terminated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ended {
    /// Level closed, all active members finished, stalled, or spent the level budget.
    Budget,
    /// Wall-clock safety net triggered.
    Clock,
    /// Job memory cap reached.
    Memory,
    /// Job work limit reached.
    Limit,
    /// External abort signal observed.
    Abort,
}

impl Ended {
    /// Converts a member stop cause into a level-run termination reason.
    pub fn of(cause: stop::Cause) -> Ended {
        match cause {
            stop::Cause::Clock => Ended::Clock,
            stop::Cause::Memory => Ended::Memory,
            stop::Cause::Limit => Ended::Limit,
            stop::Cause::Abort => Ended::Abort,
            stop::Cause::Frame => Ended::Budget,
        }
    }

    /// Combines two termination reasons, keeping the higher-priority stop cause
    /// (`Abort > Clock > Memory > Limit > Budget`).
    pub fn or(self, other: Ended) -> Ended {
        match self.rank() >= other.rank() {
            true => self,
            false => other,
        }
    }

    /// Returns `true` when the run halted early due to clock, memory, work limit, or abort.
    pub fn stopped(self) -> bool {
        matches!(
            self,
            Ended::Clock | Ended::Memory | Ended::Limit | Ended::Abort
        )
    }

    fn rank(self) -> u8 {
        match self {
            Ended::Budget => 0,
            Ended::Limit => 1,
            Ended::Memory => 2,
            Ended::Clock => 3,
            Ended::Abort => 4,
        }
    }
}

/// Whether a level run has already invoked its post-opening [`Opened`] hook.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Hook {
    /// Hook has not yet run.
    Due,
    /// Hook has already been invoked.
    Called,
}

/// Outcome of one turn on a resumable [`run::Run`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Turned {
    /// The level run finished with the given termination reason.
    Ended(Ended),
    /// The turn reached its work threshold and paused cleanly at a slice boundary.
    Paused,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RunningOn {
    position: usize,
    room: work::Units,
    from: work::Units,
    aside: work::Units,
}

impl RunningOn {
    pub(crate) fn begin<D: state::Domain>(
        position: usize,
        room: work::Units,
        state: &state::MipState<D>,
    ) -> RunningOn {
        RunningOn {
            position,
            room,
            from: state.spent(),
            aside: state.apart(),
        }
    }

    pub(crate) fn next<D: state::Domain>(
        &self,
        state: &state::MipState<D>,
        slice: work::Units,
    ) -> Option<work::Units> {
        let ran = state.spent().less(self.from);

        (ran < self.room).then(|| slice.min(self.room.less(ran)))
    }

    pub(crate) fn settle<D: state::Domain>(self, state: &mut state::MipState<D>) -> work::Units {
        let ran = state.spent().less(self.from);
        let unset = ran.less(state.apart().less(self.aside));
        state.set_aside(unset);
        state.set_past(ran);
        // Book only the portion not already set aside by the run-on's slices; slice `apart` is
        // already booked into `tally.past()` by the member that returned it.
        record::Recorder::count(state.domain_mut(), tally::Tally::passed(unset));
        if let Some(beyond) = state.beyond() {
            state.allow_past(Some(beyond.less(ran)));
        }
        tracing::debug!(
            position = self.position,
            room = self.room.get(),
            work = ran.get(),
            "ran on"
        );

        unset
    }
}

pub mod method {
    //! Closed enumeration of portfolio members and post-member passes recorded in traces and reports.

    /// Named portfolio member or post-member pass.
    ///
    /// Intentionally exhaustive so adding a new method requires explicit handling across traces,
    /// reports, and accounting.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Kind {
        /// Exact branch-and-cut search.
        BranchAndBound,
        /// Post-member primal construction passes.
        Construction,
        /// Post-member primal improvement and neighbourhood polish passes.
        Improvement,
        /// Disjoint block pre-search solver.
        Blocks,
        /// Post-opening first-point construction stages.
        FirstPoint,
    }

    impl Kind {
        /// All method kinds in canonical reporting order.
        pub const ALL: [Kind; 5] = [
            Kind::BranchAndBound,
            Kind::Construction,
            Kind::Improvement,
            Kind::Blocks,
            Kind::FirstPoint,
        ];

        /// Returns the stable `snake_case` identifier for this method kind.
        pub fn name(self) -> &'static str {
            match self {
                Kind::BranchAndBound => "branch_and_bound",
                Kind::Construction => "construction",
                Kind::Improvement => "improvement",
                Kind::Blocks => "blocks",
                Kind::FirstPoint => "first_point",
            }
        }
    }
}

pub mod schedule {
    //! Configured sequential portfolio schedule runner for single-component and turn-based split
    //! levels.

    use milp_core::control::{schedule, work};
    use milp_core::invariant;

    use crate::portfolio::run;
    use crate::{member, portfolio, state};

    /// Budget and pause threshold for one turn of an opened split-component level.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Turn {
        /// Total work budget remaining for this turn.
        pub budget: work::Units,
        /// Work-spent threshold at which the turn pauses at the next slice boundary.
        pub turn: work::Units,
    }

    impl Turn {
        /// Creates turn limits from a remaining `budget` and pause threshold `turn`.
        pub fn new(budget: work::Units, turn: work::Units) -> Turn {
            Turn { budget, turn }
        }
    }

    /// Runs one level on one component through the sequential portfolio with fixed slice and schedule
    /// settings.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Weighted {
        slice: work::Units,
        settings: schedule::Settings,
    }

    impl Weighted {
        /// Creates a portfolio runner with the given slice size and schedule settings.
        pub fn new(slice: work::Units, settings: schedule::Settings) -> Weighted {
            Weighted { slice, settings }
        }

        /// Returns the work slice size handed to each portfolio step.
        pub fn slice(self) -> work::Units {
            self.slice
        }

        /// Runs one level to completion or `budget`, forwarding each slice to `observe` and calling
        /// `opened` once after the opening pass.
        pub fn run<D: state::Domain>(
            self,
            methods: &mut [Box<dyn member::Member<D> + '_>],
            state: &mut state::MipState<D>,
            budget: work::Units,
            observe: &mut dyn FnMut(&state::MipState<D>, portfolio::Given<D::Method>),
            opened: Option<&mut dyn portfolio::Opened<D>>,
        ) -> Result<portfolio::Ended, invariant::Error> {
            portfolio::Portfolio::new(self.slice, self.settings)
                .run(methods, state, budget, observe, opened)
        }

        /// Opens one alternative of a split component before its first turn.
        pub fn open<D: state::Domain>(
            self,
            methods: &mut [Box<dyn member::Member<D> + '_>],
            state: &mut state::MipState<D>,
        ) -> Result<run::Run, invariant::Error> {
            portfolio::Portfolio::new(self.slice, self.settings).open(methods, state)
        }

        /// Advances an opened alternative for one turn against `limits`.
        pub fn turn<D: state::Domain>(
            self,
            run: &mut run::Run,
            methods: &mut [Box<dyn member::Member<D> + '_>],
            state: &mut state::MipState<D>,
            limits: Turn,
            observe: &mut dyn FnMut(&state::MipState<D>, portfolio::Given<D::Method>),
            opened: Option<&mut dyn portfolio::Opened<D>>,
        ) -> Result<portfolio::Turned, invariant::Error> {
            run.turn(
                methods,
                state,
                limits.budget,
                Some(limits.turn),
                observe,
                opened,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    mod opened {
        use milp_core::certificate::proof;
        use milp_core::control::{schedule, work};
        use milp_core::invariant;
        use milp_core::model::{level, value};
        use milp_core::space::{hold, point, shared, solution};

        use super::scripted::Domain;
        use super::{given, methods};
        use crate::portfolio::{self, run};
        use crate::{member, state};

        // A call after the opening round that charges what it is set to and notes, each time it is
        // called, how many slices had been handed out, which positions opened and which were active.
        struct Charging {
            charge: u64,
            seen: std::rc::Rc<std::cell::RefCell<Vec<(usize, Vec<usize>, Vec<usize>, u64)>>>,
            slices: std::rc::Rc<std::cell::Cell<usize>>,
        }

        impl portfolio::Opened<Domain> for Charging {
            fn opened(
                &mut self,
                _: &[Box<dyn member::Member<Domain> + '_>],
                run: &run::Run,
                state: &mut state::MipState<Domain>,
                left: work::Units,
            ) -> Result<(), invariant::Error> {
                self.seen.borrow_mut().push((
                    self.slices.get(),
                    run.applicable().to_vec(),
                    run.active(),
                    left.get(),
                ));
                if self.charge > 0 {
                    state.charge(work::Units::new(self.charge));
                }

                Ok(())
            }
        }

        fn charging(
            charge: u64,
        ) -> (
            Charging,
            std::rc::Rc<std::cell::RefCell<Vec<(usize, Vec<usize>, Vec<usize>, u64)>>>,
            std::rc::Rc<std::cell::Cell<usize>>,
        ) {
            let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let slices = std::rc::Rc::new(std::cell::Cell::new(0));

            (
                Charging {
                    charge,
                    seen: std::rc::Rc::clone(&seen),
                    slices: std::rc::Rc::clone(&slices),
                },
                seen,
                slices,
            )
        }

        // A call that charges nothing leaves the run exactly as one without it, and is made once, after
        // the opening round's slices and before any pick, with every applicable position opened.
        #[test]
        fn a_call_that_charges_nothing_leaves_the_slices_as_they_were() {
            let portfolio =
                portfolio::Portfolio::new(work::Units::new(1_000), schedule::Settings::default());
            let budget = work::Units::new(30_000);

            let mut plain = methods();
            let mut without = super::state();
            let mut once = Vec::new();
            portfolio
                .run(
                    &mut plain,
                    &mut without,
                    budget,
                    &mut given(&mut once),
                    None,
                )
                .unwrap();

            let (mut hook, seen, slices) = charging(0);
            let mut members = methods();
            let mut with = super::state();
            let mut sliced = Vec::new();
            let mut observe =
                |state: &state::MipState<Domain>, given: crate::portfolio::Given<usize>| {
                    slices.set(slices.get() + 1);
                    given_into(&mut sliced, state, given);
                };
            portfolio
                .run(
                    &mut members,
                    &mut with,
                    budget,
                    &mut observe,
                    Some(&mut hook),
                )
                .unwrap();

            assert_eq!(sliced, once);
            assert_eq!(with.spent(), without.spent());
            let seen = seen.borrow();
            assert_eq!(seen.len(), 1);
            let (at, applicable, _, left) = seen.first().cloned().unwrap();
            assert_eq!(at, 3);
            assert_eq!(applicable, vec![0, 1, 2]);
            assert_eq!(left, budget.get() - (700 + 1_300 + 2_100));
        }

        // Work the call charges counts against the budget but not in the roster's picks: the run with it
        // hands out the slices of the run without it, in the same order, and stops no later.
        #[test]
        fn work_the_call_charges_moves_no_pick() {
            let portfolio =
                portfolio::Portfolio::new(work::Units::new(1_000), schedule::Settings::default());
            let budget = work::Units::new(30_000);

            let mut plain = methods();
            let mut without = super::state();
            let mut once = Vec::new();
            portfolio
                .run(
                    &mut plain,
                    &mut without,
                    budget,
                    &mut given(&mut once),
                    None,
                )
                .unwrap();

            let (mut hook, seen, _) = charging(5_000);
            let mut members = methods();
            let mut with = super::state();
            let mut sliced = Vec::new();
            portfolio
                .run(
                    &mut members,
                    &mut with,
                    budget,
                    &mut given(&mut sliced),
                    Some(&mut hook),
                )
                .unwrap();

            assert_eq!(seen.borrow().len(), 1);
            assert!(sliced.len() < once.len());
            assert_eq!(sliced.as_slice(), once.get(..sliced.len()).unwrap());
        }

        // In turns the call is made once, at the first turn that gets past the opening round, and the
        // slices are those of one whole run with it.
        #[test]
        fn in_turns_the_call_is_made_once() {
            let portfolio =
                portfolio::Portfolio::new(work::Units::new(1_000), schedule::Settings::default());
            let budget = work::Units::new(30_000);

            let (mut hook, _, _) = charging(2_000);
            let mut whole = methods();
            let mut alone = super::state();
            let mut once = Vec::new();
            portfolio
                .run(
                    &mut whole,
                    &mut alone,
                    budget,
                    &mut given(&mut once),
                    Some(&mut hook),
                )
                .unwrap();

            for turn in [1, 1_000, 2_500] {
                let (mut hook, seen, _) = charging(2_000);
                let mut split = methods();
                let mut turned_state = super::state();
                let mut sliced = Vec::new();
                let mut run = portfolio.open(&mut split, &mut turned_state).unwrap();
                loop {
                    let left = budget.less(turned_state.spent());
                    match run
                        .turn(
                            &mut split,
                            &mut turned_state,
                            left,
                            Some(work::Units::new(turn)),
                            &mut given(&mut sliced),
                            Some(&mut hook),
                        )
                        .unwrap()
                    {
                        portfolio::Turned::Paused => {}
                        portfolio::Turned::Ended(_) => break,
                    }
                }

                assert_eq!(seen.borrow().len(), 1);
                assert_eq!(sliced, once);
                assert_eq!(turned_state.spent(), alone.spent());
            }
        }

        fn given_into(
            seen: &mut Vec<(usize, u64)>,
            _: &state::MipState<Domain>,
            given: crate::portfolio::Given<usize>,
        ) {
            seen.push((given.name, given.spent.get()));
        }

        // A point that ranks first at the running level but lies above a held level's limit is kept, not
        // installed: whatever an acceptor says of its rows, the state's held-limit check refuses it, so a
        // caller that stops at the first incumbent does not stop there.
        #[test]
        fn a_point_above_a_held_limit_is_kept() {
            let mut state = state::MipState::new(
                Domain::default(),
                level::View::new(level::Id::new(1), level::Position::Last),
                0,
            );
            state.hold(hold::Hold::new(level::Id::new(0), value::Value::from(5)));
            let solution = |witness: i128| {
                let rank = solution::Rank::new(vec![witness], Vec::new());
                solution::Solution::new(
                    point::Point::new(Vec::new()),
                    rank.clone(),
                    proof::Accepted::new(witness, rank),
                )
            };

            assert_eq!(state.offer(solution(7)), shared::Offered::Kept);
            assert!(state.incumbent().is_none());
            assert_eq!(state.offer(solution(5)), shared::Offered::Improved);
        }

        // An already-closed level (such as one closed by a pre-search pass before opening) skips the
        // post-opening hook instead of invoking it on an empty opening pass.
        #[test]
        fn an_already_closed_level_skips_the_opened_hook() {
            let portfolio =
                portfolio::Portfolio::new(work::Units::new(1_000), schedule::Settings::default());
            let mut members = methods();
            let mut state = super::state();
            let rank = solution::Rank::new(vec![10], Vec::new());
            state.offer(solution::Solution::new(
                point::Point::new(Vec::new()),
                rank.clone(),
                proof::Accepted::new(10, rank),
            ));
            state.raise(milp_core::certificate::proof::Proven::Bound(
                value::Value::from(10),
            ));
            state.resolve();

            let (mut hook, seen, _) = charging(0);
            let mut sliced = Vec::new();
            let mut run = portfolio.open(&mut members, &mut state).unwrap();
            assert!(run.applicable().is_empty());
            let turned = run
                .turn(
                    &mut members,
                    &mut state,
                    work::Units::new(10_000),
                    None,
                    &mut given(&mut sliced),
                    Some(&mut hook),
                )
                .unwrap();

            assert_eq!(
                turned,
                portfolio::Turned::Ended(crate::portfolio::Ended::Budget)
            );
            assert!(seen.borrow().is_empty());
            assert!(sliced.is_empty());
        }

        // Once the lent job has stopped for any cause (not only a work limit), `Portfolio::open` opens no
        // member and leaves no applicable members.
        #[test]
        fn portfolio_open_stops_on_any_job_stop() {
            struct CountingOpen(std::rc::Rc<std::cell::Cell<usize>>);

            impl member::Member<Domain> for CountingOpen {
                fn name(&self) -> usize {
                    0
                }

                fn setup(&self) -> member::Setup {
                    member::Setup::Never
                }

                fn open(
                    &mut self,
                    _: &mut state::MipState<Domain>,
                ) -> Result<work::Units, invariant::Error> {
                    self.0.set(self.0.get() + 1);
                    Ok(work::Units::new(1))
                }

                fn applicability(
                    &self,
                    _: milp_core::model::level::Id,
                ) -> milp_core::space::method::Applicability {
                    milp_core::space::method::Applicability::Exact
                }

                fn advance(
                    &mut self,
                    _: &mut state::MipState<Domain>,
                    _: work::Units,
                ) -> Result<milp_core::space::method::Progress, invariant::Error> {
                    Ok(milp_core::space::method::Progress::Finished {
                        spent: work::Units::new(0),
                        apart: work::Units::new(0),
                    })
                }
            }

            let portfolio =
                portfolio::Portfolio::new(work::Units::new(1_000), schedule::Settings::default());
            let opened = std::rc::Rc::new(std::cell::Cell::new(0));
            let mut members: Vec<Box<dyn member::Member<Domain>>> =
                vec![Box::new(CountingOpen(std::rc::Rc::clone(&opened)))];
            let mut state = super::state();
            let job = milp_core::control::job::Job::new(milp_core::control::work::Limit::Off, None);
            job.stop(milp_core::control::stop::Cause::Abort);
            state.lend(job);

            let run = portfolio.open(&mut members, &mut state).unwrap();

            assert_eq!(opened.get(), 0);
            assert!(run.applicable().is_empty());
        }
    }
    mod run_on {
        use milp_core::certificate::proof;
        use milp_core::control::{schedule, tally, work};
        use milp_core::invariant;
        use milp_core::model::{level, ratio, value};
        use milp_core::space::{change, method, record, shared};

        use crate::portfolio::tests::scripted::{self, Domain, Scripted};
        use crate::{member, portfolio, state};

        // A method that offers an incumbent and then raises the bound a step a slice, 1,000 units each,
        // asking to run on for `room` once the share is spent when it is given one.
        fn methods(room: Option<u64>) -> Vec<Box<dyn member::Member<Domain>>> {
            let raising = Scripted::new(
                0,
                std::iter::once((1_000, Some(20), None))
                    .chain((1..=20).map(|bound| (1_000, None, Some(bound))))
                    .collect(),
            );

            vec![Box::new(match room {
                Some(room) => raising.running_on(room),
                None => raising,
            })]
        }

        fn run(
            room: Option<u64>,
            beyond: Option<u64>,
        ) -> (Vec<(usize, u64)>, state::MipState<Domain>) {
            let portfolio =
                portfolio::Portfolio::new(work::Units::new(1_000), schedule::Settings::default());
            let mut members = methods(room);
            let mut state = state::MipState::new(
                Domain::default(),
                level::View::new(level::Id::new(0), level::Position::Last),
                0,
            );
            state.allow_past(beyond.map(work::Units::new));
            let mut seen = Vec::new();
            let mut given = |_: &state::MipState<Domain>, given: portfolio::Given<usize>| {
                seen.push((given.name, given.spent.get()));
            };
            portfolio
                .run(
                    &mut members,
                    &mut state,
                    work::Units::new(5_000),
                    &mut given,
                    None,
                )
                .unwrap();

            (seen, state)
        }

        // A member that asks for nothing past the share leaves the run as it was: the same slices, no
        // work set aside or charged past every share, the allowance as given.
        #[test]
        fn a_run_on_nobody_asks_for_changes_nothing() {
            let (seen, state) = run(None, Some(10_000));

            assert_eq!(seen.len(), 5);
            assert_eq!(state.spent(), work::Units::new(5_000));
            assert_eq!(state.apart(), work::Units::new(0));
            assert_eq!(state.past(), work::Units::new(0));
            assert_eq!(state.beyond(), Some(work::Units::new(10_000)));
        }

        // Asked for, the run-on hands the member slices past the share until its work since reaches what
        // it asked: all of it set aside, charged past every share and drawn from the allowance.
        #[test]
        fn a_run_on_is_charged_past_every_share_and_drawn_from_the_allowance() {
            let (seen, state) = run(Some(3_000), Some(10_000));

            assert_eq!(seen.len(), 8);
            assert_eq!(state.spent(), work::Units::new(8_000));
            assert_eq!(state.apart(), work::Units::new(3_000));
            assert_eq!(state.past(), work::Units::new(3_000));
            assert_eq!(state.beyond(), Some(work::Units::new(7_000)));
            assert_eq!(
                state.bound(),
                Some(proof::Proven::Bound(value::Value::from(7)))
            );
        }

        // A run-on stops once the level closes, short of what it asked, and charges only what it spent.
        #[test]
        fn a_run_on_stops_where_the_level_closes() {
            let (seen, state) = run(Some(100_000), None);

            assert_eq!(seen.len(), 21);
            assert_eq!(state.past(), work::Units::new(16_000));
            assert_eq!(
                state.bound(),
                Some(proof::Proven::Bound(value::Value::from(20)))
            );
            assert_eq!(state.beyond(), None);
        }

        // The run-on's last slice is cut to what is left of what the member asked, so the level runs on
        // for exactly that and draws no more from the allowance.
        #[test]
        fn a_run_on_ends_on_what_it_asked() {
            let (seen, state) = run(Some(2_500), Some(10_000));

            assert_eq!(seen.len(), 8);
            assert_eq!(seen.last(), Some(&(0, 500)));
            assert_eq!(state.past(), work::Units::new(2_500));
            assert_eq!(state.beyond(), Some(work::Units::new(7_500)));
        }

        // A member asking to run on for less than one slice is given none, so a nearly spent allowance
        // is never overdrawn by a whole slice.
        #[test]
        fn a_run_on_shorter_than_a_slice_is_not_taken() {
            let (seen, state) = run(Some(500), Some(10_000));

            assert_eq!(seen.len(), 5);
            assert_eq!(state.past(), work::Units::new(0));
            assert_eq!(state.beyond(), Some(work::Units::new(10_000)));
        }

        // A level run in turns, as a split level's alternatives are, never runs on: each alternative holds
        // the share, so a run-on each would take the level past one share.
        #[test]
        fn a_level_run_in_turns_never_runs_on() {
            let portfolio =
                portfolio::Portfolio::new(work::Units::new(1_000), schedule::Settings::default());
            let mut members = methods(Some(3_000));
            let mut state = state::MipState::new(
                Domain::default(),
                level::View::new(level::Id::new(0), level::Position::Last),
                0,
            );
            state.allow_past(Some(work::Units::new(10_000)));
            let budget = work::Units::new(5_000);
            let mut ignore = |_: &state::MipState<Domain>, _: portfolio::Given<usize>| {};
            let mut run = portfolio.open(&mut members, &mut state).unwrap();
            loop {
                let left = budget.less(state.spent());
                let turned = run
                    .turn(
                        &mut members,
                        &mut state,
                        left,
                        Some(work::Units::new(1_000)),
                        &mut ignore,
                        None,
                    )
                    .unwrap();
                if turned != portfolio::Turned::Paused {
                    break;
                }
            }

            assert_eq!(state.spent(), work::Units::new(5_000));
            assert_eq!(state.past(), work::Units::new(0));
            assert_eq!(state.beyond(), Some(work::Units::new(10_000)));
        }

        // A method that offers `offer` as an incumbent, if any, and raises the bound a step a slice for
        // `raises` slices, and then spends its slices on nothing, 1,000 units each, asking to run on for
        // 5,000 once the share of 5,000 is spent, under the run-on gate `gate`; what it ran on for.
        fn gated(offer: Option<i128>, raises: i128, gate: schedule::Stall) -> work::Units {
            let settings = schedule::Settings {
                run_on: gate,
                ..schedule::Settings::default()
            };
            let portfolio = portfolio::Portfolio::new(work::Units::new(1_000), settings);
            let script = std::iter::once((1_000, offer, None))
                .chain((1..=raises).map(|bound| (1_000, None, Some(bound))))
                .chain((0..20).map(|_| (1_000, None, None)))
                .collect();
            let mut members: Vec<Box<dyn member::Member<Domain>>> =
                vec![Box::new(Scripted::new(0, script).running_on(5_000))];
            let mut state = state::MipState::new(
                Domain::default(),
                level::View::new(level::Id::new(0), level::Position::Last),
                0,
            );
            state.allow_past(Some(work::Units::new(100_000)));
            let mut ignore = |_: &state::MipState<Domain>, _: portfolio::Given<usize>| {};
            portfolio
                .run(
                    &mut members,
                    &mut state,
                    work::Units::new(5_000),
                    &mut ignore,
                    None,
                )
                .unwrap();

            state.past()
        }

        // Under the run-on gate, a level whose gap stopped closing well inside its share takes no run-on,
        // one still closing it at the share's end runs on until it stops, and with the gate off both run
        // on for all they asked; a level whose gap never closed runs on under `After` and not under `Quiet`.
        #[test]
        fn a_run_on_is_taken_only_while_the_gap_is_closing() {
            let quarter = ratio::Ratio::new(1, 4).unwrap();
            let after = schedule::Stall::After(quarter);

            let quiet = schedule::Stall::Quiet(quarter);

            assert_eq!(
                gated(Some(20), 1, schedule::Stall::Off),
                work::Units::new(5_000)
            );
            assert_eq!(gated(Some(20), 1, after), work::Units::new(0));
            assert_eq!(
                gated(Some(20), 5, schedule::Stall::Off),
                work::Units::new(5_000)
            );
            // The gap last closes at 6,000 of the level's work, the first run-on slice; at 8,000 the
            // 2,000 since reach a quarter of it, so the run-on ends there.
            assert_eq!(gated(Some(20), 5, after), work::Units::new(3_000));
            assert_eq!(gated(Some(20), 5, quiet), work::Units::new(3_000));
            assert_eq!(gated(None, 0, after), work::Units::new(5_000));
            assert_eq!(gated(None, 0, quiet), work::Units::new(0));
        }

        #[derive(Default)]
        struct CountingDomain {
            counters: record::Counters,
            tally: tally::Tally,
        }

        impl record::Recorder for CountingDomain {
            fn count(&mut self, tally: tally::Tally) {
                self.tally = self.tally.add(tally);
            }

            fn time(&mut self, _: record::Span) {}

            fn event(&mut self, _: record::Event) {}
        }

        impl state::Domain for CountingDomain {
            type Witness = i128;
            type Rank = i128;
            type Method = usize;

            fn rank(&self, witness: &i128, _: level::Id) -> Option<i128> {
                Some(*witness)
            }

            fn value(&self, rank: &i128) -> value::Value {
                value::Value::from(*rank)
            }

            fn counters(&self) -> &record::Counters {
                &self.counters
            }

            fn switched(&mut self, _: level::View) {}

            fn found(&mut self, _: usize, _: level::Id, _: value::Value) {}

            fn proved(&mut self, _: level::Id, _: proof::Proven) {}

            fn fixed(&mut self, _: level::Id, _: change::Change) {}
        }

        // A member that runs on for `room`, returning `apart` on each run-on slice and booking
        // `Tally::passed(apart)` itself (mirroring `Search::advance` during a run-on slice).
        struct ApartRunner {
            slice_index: usize,
            run_on_from: usize,
            apart_per_run_on_slice: u64,
            room: u64,
        }

        impl member::Member<CountingDomain> for ApartRunner {
            fn name(&self) -> usize {
                0
            }

            fn setup(&self) -> member::Setup {
                member::Setup::Never
            }

            fn applicability(&self, _: level::Id) -> method::Applicability {
                method::Applicability::Exact
            }

            fn runs_on(&self, state: &state::MipState<CountingDomain>) -> Option<work::Units> {
                shared::Shared::open(state).then_some(work::Units::new(self.room))
            }

            fn advance(
                &mut self,
                state: &mut state::MipState<CountingDomain>,
                slice: work::Units,
            ) -> Result<method::Progress, invariant::Error> {
                let idx = self.slice_index;
                self.slice_index += 1;
                if idx == 0 {
                    state.offer(scripted::solution(20));
                } else {
                    state.raise(proof::Proven::Bound(value::Value::from(idx as i128)));
                }
                let spent = work::Units::new(1_000).min(slice);
                let apart = match idx >= self.run_on_from {
                    true => {
                        let apart = work::Units::new(self.apart_per_run_on_slice).min(spent);
                        shared::Shared::count(state, tally::Tally::passed(apart));
                        apart
                    }
                    false => work::Units::new(0),
                };

                Ok(method::Progress::Working {
                    spent,
                    apart,
                    setup: work::Units::new(0),
                })
            }
        }

        // When a member returns nonzero `apart` during a run-on slice and books `Tally::passed(apart)`
        // itself, `RunningOn::settle` books only the unset remainder so `tally.past()` equals the exact
        // run-on work without double-booking.
        #[test]
        fn a_run_on_does_not_double_book_slice_apart_into_tally_past() {
            let portfolio =
                portfolio::Portfolio::new(work::Units::new(1_000), schedule::Settings::default());
            let mut members: Vec<Box<dyn member::Member<CountingDomain>>> =
                vec![Box::new(ApartRunner {
                    slice_index: 0,
                    run_on_from: 5,
                    apart_per_run_on_slice: 250,
                    room: 3_000,
                })];
            let mut state = state::MipState::new(
                CountingDomain::default(),
                level::View::new(level::Id::new(0), level::Position::Last),
                0,
            );
            state.allow_past(Some(work::Units::new(10_000)));
            let mut ignore = |_: &state::MipState<CountingDomain>, _: portfolio::Given<usize>| {};
            portfolio
                .run(
                    &mut members,
                    &mut state,
                    work::Units::new(5_000),
                    &mut ignore,
                    None,
                )
                .unwrap();

            assert_eq!(state.spent(), work::Units::new(8_000));
            assert_eq!(state.apart(), work::Units::new(3_000));
            assert_eq!(state.past(), work::Units::new(3_000));
            assert_eq!(state.beyond(), Some(work::Units::new(7_000)));
            assert_eq!(state.domain().tally.past(), work::Units::new(3_000));
        }
    }
    mod scripted {
        use milp_core::certificate::proof;
        use milp_core::control::{tally, work};
        use milp_core::invariant;
        use milp_core::model::{level, value};
        use milp_core::space::{change, method, point, record, solution};

        use crate::{member, state};

        // A domain whose witnesses are their own values at every level.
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
            type Witness = i128;
            type Rank = i128;
            type Method = usize;

            fn rank(&self, witness: &i128, _: level::Id) -> Option<i128> {
                Some(*witness)
            }

            fn value(&self, rank: &i128) -> value::Value {
                value::Value::from(*rank)
            }

            fn counters(&self) -> &record::Counters {
                &self.counters
            }

            fn switched(&mut self, _: level::View) {}

            fn found(&mut self, _: usize, _: level::Id, _: value::Value) {}

            fn proved(&mut self, _: level::Id, _: proof::Proven) {}

            fn fixed(&mut self, _: level::Id, _: change::Change) {}
        }

        // A method that spends, offers and raises what its script says, one entry a slice, and finishes
        // after the last. Opened for the first time it hands back what it read, if it reads, and from
        // then on it is closed to the level, if what it reads closes it. Closed when a level's run ends,
        // it raises the bound it left, if it leaves one, and hands back what that cost. Once a level's
        // share is spent it asks to run on for what it is set to, while the level is open, and set so it
        // spends no more than the slice it is given.
        pub(super) struct Scripted {
            name: usize,
            script: Vec<(u64, Option<i128>, Option<i128>)>,
            next: usize,
            reads: u64,
            closes: bool,
            opened: u32,
            left: Option<(u64, i128)>,
            closed: std::rc::Rc<std::cell::Cell<u32>>,
            runs_on: Option<u64>,
        }

        impl Scripted {
            pub(super) fn new(
                name: usize,
                script: Vec<(u64, Option<i128>, Option<i128>)>,
            ) -> Scripted {
                Scripted {
                    name,
                    script,
                    next: 0,
                    reads: 0,
                    closes: false,
                    opened: 0,
                    left: None,
                    closed: std::rc::Rc::default(),
                    runs_on: None,
                }
            }

            // The method asking to run on for `units` once the share is spent, while the level is open.
            pub(super) fn running_on(self, units: u64) -> Scripted {
                Scripted {
                    runs_on: Some(units),
                    ..self
                }
            }

            // The method leaving `bound` to be raised, for `units`, when a level's run ends, counting
            // each close in `closed`.
            pub(super) fn leaving(
                self,
                units: u64,
                bound: i128,
                closed: std::rc::Rc<std::cell::Cell<u32>>,
            ) -> Scripted {
                Scripted {
                    left: Some((units, bound)),
                    closed,
                    ..self
                }
            }

            // The method reading this much the first time a level is opened.
            pub(super) fn reading(self, units: u64) -> Scripted {
                Scripted {
                    reads: units,
                    ..self
                }
            }

            // The method closed to every level by what it reads at the first opening.
            pub(super) fn closing(self) -> Scripted {
                Scripted {
                    closes: true,
                    ..self
                }
            }
        }

        impl member::Member<Domain> for Scripted {
            fn name(&self) -> usize {
                self.name
            }

            fn setup(&self) -> member::Setup {
                member::Setup::Never
            }

            fn open(
                &mut self,
                _: &mut state::MipState<Domain>,
            ) -> Result<work::Units, invariant::Error> {
                self.opened += 1;

                Ok(work::Units::new(match self.opened {
                    1 => self.reads,
                    _ => 0,
                }))
            }

            fn close(
                &mut self,
                state: &mut state::MipState<Domain>,
            ) -> Result<work::Units, invariant::Error> {
                self.closed.set(self.closed.get() + 1);
                let Some((units, bound)) = self.left.take() else {
                    return Ok(work::Units::new(0));
                };
                state.raise(proof::Proven::Bound(value::Value::from(bound)));

                Ok(work::Units::new(units))
            }

            fn runs_on(&self, state: &state::MipState<Domain>) -> Option<work::Units> {
                self.runs_on
                    .filter(|_| milp_core::space::shared::Shared::open(state))
                    .map(work::Units::new)
            }

            fn applicability(&self, _: level::Id) -> method::Applicability {
                match self.closes && self.opened > 0 {
                    true => method::Applicability::Blocked(method::BlockReason::Epigraph),
                    false => method::Applicability::Exact,
                }
            }

            fn advance(
                &mut self,
                state: &mut state::MipState<Domain>,
                slice: work::Units,
            ) -> Result<method::Progress, invariant::Error> {
                let Some((spent, offer, raise)) = self.script.get(self.next).copied() else {
                    return Ok(method::Progress::Finished {
                        spent: work::Units::new(0),
                        apart: work::Units::new(0),
                    });
                };
                self.next += 1;
                if let Some(value) = offer {
                    state.offer(solution(value));
                }
                if let Some(bound) = raise {
                    state.raise(proof::Proven::Bound(value::Value::from(bound)));
                }
                let spent = match self.runs_on {
                    Some(_) => work::Units::new(spent).min(slice),
                    None => work::Units::new(spent),
                };
                let apart = work::Units::new(0);

                Ok(match self.next == self.script.len() {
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

    use milp_core::certificate::proof;
    use milp_core::control::{schedule, work};
    use milp_core::model::{level, value};

    use crate::{member, portfolio, state};

    // Three methods, each slice spending its own amount: the first offers a worse point then a
    // better one, the second raises the bound slowly, the third finishes after two slices.
    fn methods() -> Vec<Box<dyn member::Member<scripted::Domain>>> {
        vec![
            Box::new(scripted::Scripted::new(
                0,
                vec![(700, Some(40), None), (900, Some(31), None)],
            )),
            Box::new(scripted::Scripted::new(
                1,
                (0..40).map(|step| (1_300, None, Some(step))).collect(),
            )),
            Box::new(scripted::Scripted::new(
                2,
                vec![(2_100, Some(35), None), (500, None, None)],
            )),
        ]
    }

    fn state() -> state::MipState<scripted::Domain> {
        state::MipState::new(
            scripted::Domain::default(),
            level::View::new(level::Id::new(0), level::Position::Last),
            0,
        )
    }

    fn given(
        seen: &mut Vec<(usize, u64)>,
    ) -> impl FnMut(&state::MipState<scripted::Domain>, portfolio::Given<usize>) + '_ {
        move |_, given| seen.push((given.name, given.spent.get()))
    }

    // A level handed out in turns of any size, each against what the whole run has left, gives the
    // slices one run gives, in the same order, and ends where it ends.
    #[test]
    fn turns_against_what_is_left_give_the_slices_of_one_run() {
        let portfolio =
            portfolio::Portfolio::new(work::Units::new(1_000), schedule::Settings::default());
        let budget = work::Units::new(30_000);

        let mut whole = methods();
        let mut alone = state();
        let mut once = Vec::new();
        portfolio
            .run(&mut whole, &mut alone, budget, &mut given(&mut once), None)
            .unwrap();

        for turn in [1, 1_000, 2_500, 9_999] {
            let mut split = methods();
            let mut turned_state = state();
            let mut seen = Vec::new();
            let mut run = portfolio.open(&mut split, &mut turned_state).unwrap();
            let mut turns = 0;
            loop {
                let left = budget.less(turned_state.spent());
                match run
                    .turn(
                        &mut split,
                        &mut turned_state,
                        left,
                        Some(work::Units::new(turn)),
                        &mut given(&mut seen),
                        None,
                    )
                    .unwrap()
                {
                    portfolio::Turned::Paused => turns += 1,
                    portfolio::Turned::Ended(_) => break,
                }
            }

            assert!(turns > 0);
            assert_eq!(seen, once);
            assert_eq!(turned_state.spent(), alone.spent());
            assert_eq!(turned_state.value(), alone.value());
            assert_eq!(turned_state.bound(), alone.bound());
        }
    }

    // A turn pauses at the first slice boundary at or past its own work, never inside a slice.
    #[test]
    fn a_turn_pauses_at_the_first_slice_boundary_past_its_work() {
        let portfolio =
            portfolio::Portfolio::new(work::Units::new(1_000), schedule::Settings::default());
        let mut split = methods();
        let mut turned_state = state();
        let mut seen = Vec::new();
        let mut run = portfolio.open(&mut split, &mut turned_state).unwrap();

        let first = run
            .turn(
                &mut split,
                &mut turned_state,
                work::Units::new(30_000),
                Some(work::Units::new(1_500)),
                &mut given(&mut seen),
                None,
            )
            .unwrap();

        assert_eq!(first, portfolio::Turned::Paused);
        assert_eq!(seen, vec![(0, 700), (1, 1_300)]);
        assert_eq!(turned_state.spent(), work::Units::new(2_000));
    }

    // What a member reads when a level opens is charged outside every slice: the slices are those of
    // a run in which no member reads, one by one, in one run and in turns, the budget is tested
    // without it, and the state's work is higher by what was read, once however often the level is
    // opened again.
    #[test]
    fn what_a_member_reads_at_a_levels_opening_is_charged_outside_every_slice() {
        let portfolio =
            portfolio::Portfolio::new(work::Units::new(1_000), schedule::Settings::default());
        let budget = work::Units::new(30_000);
        let read = 4_321;
        let reading = || {
            let mut members = methods();
            *members.get_mut(1).unwrap() = Box::new(
                scripted::Scripted::new(1, (0..40).map(|step| (1_300, None, Some(step))).collect())
                    .reading(read),
            );
            members
        };

        let mut plain = methods();
        let mut without = state();
        let mut once = Vec::new();
        portfolio
            .run(
                &mut plain,
                &mut without,
                budget,
                &mut given(&mut once),
                None,
            )
            .unwrap();

        let mut members = reading();
        let mut with = state();
        let mut seen = Vec::new();
        portfolio
            .run(&mut members, &mut with, budget, &mut given(&mut seen), None)
            .unwrap();
        assert_eq!(seen, once);
        assert_eq!(with.spent(), without.spent().add(work::Units::new(read)));
        assert_eq!(with.value(), without.value());
        assert_eq!(with.bound(), without.bound());

        let mut split = reading();
        let mut turned_state = state();
        let mut turned = Vec::new();
        let mut run = portfolio.open(&mut split, &mut turned_state).unwrap();
        assert_eq!(turned_state.spent(), work::Units::new(read));
        let again = portfolio.open(&mut split, &mut turned_state).unwrap();
        assert_eq!(turned_state.spent(), work::Units::new(read));
        assert_eq!(again, run);
        loop {
            // What the whole run has left, with the reading outside it as in one run.
            let left = budget.less(turned_state.spent().less(work::Units::new(read)));
            match run
                .turn(
                    &mut split,
                    &mut turned_state,
                    left,
                    Some(work::Units::new(2_500)),
                    &mut given(&mut turned),
                    None,
                )
                .unwrap()
            {
                portfolio::Turned::Paused => {}
                portfolio::Turned::Ended(_) => break,
            }
        }
        assert_eq!(turned, once);
        assert_eq!(turned_state.spent(), with.spent());
    }

    // What a member leaves to do when a level's run ends is done once, as the run ends, outside every
    // slice: the slices are those of a run in which no member leaves anything, in one run and in
    // turns, no pause closes a member, and the state's work and bound take what the close did.
    #[test]
    fn what_a_member_leaves_at_a_levels_end_is_done_once_outside_every_slice() {
        let portfolio =
            portfolio::Portfolio::new(work::Units::new(1_000), schedule::Settings::default());
        let budget = work::Units::new(30_000);
        let (cost, bound) = (2_345, 77);
        let leaving = |closed: &std::rc::Rc<std::cell::Cell<u32>>| {
            let mut members = methods();
            *members.get_mut(1).unwrap() = Box::new(
                scripted::Scripted::new(1, (0..40).map(|step| (1_300, None, Some(step))).collect())
                    .leaving(cost, bound, std::rc::Rc::clone(closed)),
            );
            members
        };

        let mut plain = methods();
        let mut without = state();
        let mut once = Vec::new();
        portfolio
            .run(
                &mut plain,
                &mut without,
                budget,
                &mut given(&mut once),
                None,
            )
            .unwrap();

        let closed = std::rc::Rc::default();
        let mut members = leaving(&closed);
        let mut with = state();
        let mut seen = Vec::new();
        portfolio
            .run(&mut members, &mut with, budget, &mut given(&mut seen), None)
            .unwrap();
        assert_eq!(seen, once);
        assert_eq!(closed.get(), 1);
        assert_eq!(with.spent(), without.spent().add(work::Units::new(cost)));
        assert_eq!(with.value(), without.value());
        assert_eq!(
            with.bound(),
            Some(proof::Proven::Bound(value::Value::from(bound)))
        );

        let closed = std::rc::Rc::default();
        let mut split = leaving(&closed);
        let mut turned_state = state();
        let mut turned = Vec::new();
        let mut run = portfolio.open(&mut split, &mut turned_state).unwrap();
        let mut turns = 0;
        loop {
            let left = budget.less(turned_state.spent());
            match run
                .turn(
                    &mut split,
                    &mut turned_state,
                    left,
                    Some(work::Units::new(2_500)),
                    &mut given(&mut turned),
                    None,
                )
                .unwrap()
            {
                portfolio::Turned::Paused => {
                    turns += 1;
                    assert_eq!(closed.get(), 0);
                }
                portfolio::Turned::Ended(_) => break,
            }
        }
        assert!(turns > 0);
        assert_eq!(turned, once);
        assert_eq!(closed.get(), 1);
        assert_eq!(turned_state.spent(), with.spent());
        assert_eq!(turned_state.bound(), with.bound());
    }

    // Every member reads before any member answers for the level: one that what it reads closes
    // gets no slice, its opening slice included, and the others take theirs as though it were not
    // seated.
    #[test]
    fn a_member_closed_by_what_it_reads_is_off_the_roster_before_its_opening_slice() {
        let portfolio =
            portfolio::Portfolio::new(work::Units::new(1_000), schedule::Settings::default());
        let budget = work::Units::new(30_000);

        let mut seated = methods();
        seated.insert(
            0,
            Box::new(
                scripted::Scripted::new(7, vec![(900, Some(1), None), (900, None, None)]).closing(),
            ),
        );
        let mut closed = state();
        let mut seen = Vec::new();
        portfolio
            .run(
                &mut seated,
                &mut closed,
                budget,
                &mut given(&mut seen),
                None,
            )
            .unwrap();

        let mut plain = methods();
        let mut without = state();
        let mut once = Vec::new();
        portfolio
            .run(
                &mut plain,
                &mut without,
                budget,
                &mut given(&mut once),
                None,
            )
            .unwrap();

        assert!(seen.iter().all(|(name, _)| *name != 7));
        assert_eq!(seen, once);
        assert_eq!(closed.spent(), without.spent());
        assert_eq!(closed.value(), without.value());
    }

    // Dropping an incumbent a held limit breaks leaves the bound, and keeps one within every limit
    // or past only a limit at an exempt level.
    #[test]
    fn release_drops_only_an_incumbent_outside_the_held_limits() {
        let mut held = state();
        held.offer(scripted::solution(31));
        held.raise(proof::Proven::Bound(value::Value::from(20)));
        held.hold(milp_core::space::hold::Hold::new(
            level::Id::new(0),
            value::Value::from(31),
        ));
        held.release(&[]);
        assert_eq!(held.value(), Some(value::Value::from(31)));

        held.hold(milp_core::space::hold::Hold::new(
            level::Id::new(0),
            value::Value::from(30),
        ));
        held.release(&[level::Id::new(0)]);
        assert_eq!(held.value(), Some(value::Value::from(31)));
        held.release(&[level::Id::new(1)]);
        assert_eq!(held.value(), None);
        assert_eq!(held.found_by(), None);
        assert_eq!(
            held.bound(),
            Some(proof::Proven::Bound(value::Value::from(20)))
        );
    }

    mod stall {
        use milp_core::certificate::proof;
        use milp_core::control::{schedule, work};
        use milp_core::model::{level, ratio, value};

        use crate::portfolio::tests::scripted;
        use crate::{member, portfolio, state};

        // Two methods in fixed sequential order: the first offers an incumbent and finishes on its
        // opening slice, and the second raises the bound three times and then spends its slices on
        // nothing.
        fn methods() -> Vec<Box<dyn member::Member<scripted::Domain>>> {
            vec![
                Box::new(scripted::Scripted::new(0, vec![(700, Some(40), None)])),
                Box::new(scripted::Scripted::new(
                    1,
                    [10, 20, 30]
                        .into_iter()
                        .map(|bound| (1_300, None, Some(bound)))
                        .chain((0..40).map(|_| (1_300, None, None)))
                        .collect(),
                )),
            ]
        }

        fn run(
            stall: schedule::Stall,
            position: level::Position,
        ) -> (Vec<(usize, u64)>, work::Units) {
            let settings = schedule::Settings {
                stall,
                ..schedule::Settings::default()
            };
            let portfolio = portfolio::Portfolio::new(work::Units::new(1_000), settings);
            let mut members = methods();
            let mut state = state::MipState::new(
                scripted::Domain::default(),
                level::View::new(level::Id::new(0), position),
                0,
            );
            let mut seen = Vec::new();
            let mut given = |_: &state::MipState<scripted::Domain>,
                             given: portfolio::Given<usize>| {
                seen.push((given.name, given.spent.get()));
            };
            portfolio
                .run(
                    &mut members,
                    &mut state,
                    work::Units::new(40_000),
                    &mut given,
                    None,
                )
                .unwrap();
            assert_eq!(state.value(), Some(value::Value::from(40)));
            assert_eq!(
                state.bound(),
                Some(proof::Proven::Bound(value::Value::from(30)))
            );

            (seen, state.spent())
        }

        // A level a later level follows ends once the work since its gap last closed reaches the set
        // part of the work up to then, with the slices of the run that does not stop up to where it
        // stops; the last level, with no later level to leave the work to, runs as though the setting
        // were off.
        #[test]
        fn a_level_a_later_level_follows_ends_once_its_gap_stops_closing() {
            let after = schedule::Stall::After(ratio::Ratio::new(1, 1).unwrap());
            let (off, spent) = run(schedule::Stall::Off, level::Position::Earlier);
            let (stalled, short) = run(after, level::Position::Earlier);
            let (last, all) = run(after, level::Position::Last);

            assert!(spent >= work::Units::new(40_000));
            assert!(stalled.len() < off.len());
            assert_eq!(off.get(..stalled.len()), Some(stalled.as_slice()));
            // The gap last closed on the second method's third slice: the run stops at the first slice
            // boundary at which as much work again has been spent since.
            let through: Vec<u64> = stalled
                .iter()
                .scan(0, |sum, (_, spent)| {
                    *sum += spent;
                    Some(*sum)
                })
                .collect();
            let third = stalled
                .iter()
                .enumerate()
                .filter(|(_, (name, _))| *name == 1)
                .nth(2)
                .map(|(at, _)| at)
                .unwrap();
            let closing = *through.get(third).unwrap();
            let before = *through.get(through.len() - 2).unwrap();
            assert_eq!(short.get(), *through.last().unwrap());
            assert!(short.get() >= 2 * closing && before < 2 * closing);
            assert_eq!((last, all), (off, spent));
        }
    }
}
