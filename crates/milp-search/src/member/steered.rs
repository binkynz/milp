//! Post-member steered and unsteered construction pass.

pub mod after {
    //! Settings controlling steered constructions executed after portfolio members finish.

    use milp_core::model::ratio;

    use crate::heur::steered as heur_steered;
    use crate::member::steered;

    /// Configuration for post-member steered constructions.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct After {
        /// Reading cap per construction in multiples of problem nonzeros.
        pub readings: u64,
        /// Optional fraction of work spent at the level capping each construction's entries.
        pub share: Option<ratio::Ratio>,
        /// Optional absolute cap on entries any single construction may read.
        pub entries: Option<u64>,
        /// Early-stop condition once a construction finds a point or rival.
        pub stop: Stop,
        /// Chore execution order.
        pub order: Order,
        /// Optional row-pressure fallback rounds when an unheld level finds no point.
        pub fallback: Fallback,
    }

    impl Default for After {
        fn default() -> After {
            After {
                readings: 16,
                share: None,
                entries: None,
                stop: Stop::Never,
                order: Order::Queued,
                fallback: Fallback::Off,
            }
        }
    }

    /// Fallback policy when primary steered constructions find no point on an unheld level.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Fallback {
        /// Do not run fallback rounds.
        #[default]
        Off,
        /// Re-run constructions ordered by row pressure (optionally preceded by pressure-tied cost order).
        Pressed {
            /// Whether to run a cost-with-pressure-ties round before pure pressure order.
            tied: Tied,
            /// Row weighting scheme for row pressure.
            weight: Weight,
            /// Maximum fill backtracks allowed per fallback round.
            backtracks: u32,
        },
    }

    impl Fallback {
        /// Returns the ordered `(fill_order, backtracks)` rounds to run after the primary cost round.
        pub fn rounds(self) -> Vec<(heur_steered::Order, u64)> {
            match self {
                Fallback::Off => Vec::new(),
                Fallback::Pressed {
                    tied,
                    weight,
                    backtracks,
                } => {
                    let backtracks = u64::from(backtracks);
                    let first = match tied {
                        Tied::First => Some((heur_steered::Order::Tied, backtracks)),
                        Tied::Skipped => None,
                    };
                    first
                        .into_iter()
                        .chain([(heur_steered::Order::Pressure(weight.fill()), backtracks)])
                        .collect()
                }
            }
        }
    }

    /// Whether fallback runs a cost-ordered round with pressure tie-breaking before pure pressure order.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Tied {
        /// Go straight to pure row-pressure order.
        #[default]
        Skipped,
        /// Run a pressure-tied cost round first.
        First,
    }

    /// Row weighting used during row-pressure fallback rounds.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Weight {
        /// Weigh every row equally.
        #[default]
        Even,
        /// Weigh rows by tightness.
        Tight,
    }

    impl Weight {
        /// Converts to the underlying [`heur_steered::Weight`] read by the fill heuristic.
        pub fn fill(self) -> heur_steered::Weight {
            match self {
                Weight::Even => heur_steered::Weight::Even,
                Weight::Tight => heur_steered::Weight::Tight,
            }
        }
    }

    /// Order in which post-member steered construction chores execute.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Order {
        /// Run in default publication queue order (`Shortfall`, `Open`, `Close`, `Value`).
        #[default]
        Queued,
        /// Run `Shortfall` last and only when the level still holds no point.
        ShortfallLast,
    }

    impl Order {
        /// Returns the four chores in execution order.
        pub fn chores(self) -> [steered::Chore; 4] {
            match self {
                Order::Queued => steered::Chore::ALL,
                Order::ShortfallLast => [
                    steered::Chore::Open,
                    steered::Chore::Close,
                    steered::Chore::Value,
                    steered::Chore::Shortfall,
                ],
            }
        }

        /// Returns `true` if `chore` should execute given whether the level already holds a point.
        pub fn runs(self, chore: steered::Chore, held: bool) -> bool {
            match self {
                Order::Queued => true,
                Order::ShortfallLast => chore != steered::Chore::Shortfall || !held,
            }
        }
    }

    /// Early-stop criterion across post-member steered constructions.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Stop {
        /// Run all scheduled chores.
        #[default]
        Never,
        /// On an unheld level, stop at the first ranked point and return it for polishing.
        Point,
        /// On a held level, stop at the first rival solution found.
        Rival,
    }
}
pub mod gate {
    //! Level-state gating rules for first-order members and post-member steered constructions.

    use milp_core::certificate::proof;
    use milp_core::control::work;
    use milp_core::model::{ratio, value};
    use milp_core::space::shared::Shared as _;

    use crate::ledger;
    use crate::portfolio::method;
    use crate::state;

    /// Whose incumbent qualifies for gap-based gating under [`Gate::Gapped`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum By {
        /// Only incumbents found by a portfolio member (excluding post-member polish and first-point).
        #[default]
        Member,
        /// Any incumbent regardless of finder.
        Any,
    }

    impl By {
        /// Returns `true` when an incumbent found by `found_by` qualifies under this filter.
        pub fn admits(self, found_by: Option<method::Kind>) -> bool {
            match self {
                By::Any => true,
                // Exhaustive so every method kind is classified explicitly.
                By::Member => match found_by {
                    Some(method::Kind::BranchAndBound | method::Kind::Blocks) => true,
                    Some(
                        method::Kind::Construction
                        | method::Kind::Improvement
                        | method::Kind::FirstPoint,
                    )
                    | None => false,
                },
            }
        }
    }

    /// Which incumbents count as holding a point for steered-construction gating.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Held {
        /// Any incumbent counts as held.
        #[default]
        Any,
        /// Incumbents produced by the first-point stages do not count as held.
        Unstarted,
    }

    impl Held {
        /// Returns `true` when `value` counts as held given `started` (whether first-point found it).
        pub fn holds(self, value: Option<value::Value>, started: bool) -> bool {
            match self {
                Held::Any => value.is_some(),
                Held::Unstarted => value.is_some() && !started,
            }
        }
    }

    /// Deterministic level-state gate opening first-order work without inspecting remaining budget.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Gate {
        /// Always open.
        #[default]
        Always,
        /// Open once the level has spent at least `after` units while its root LP remains unsolved.
        Unrooted {
            /// Minimum work spent at the level before opening.
            after: work::Units,
        },
        /// Open only while the level holds no incumbent.
        Unheld,
        /// Open while unheld or while a qualifying incumbent stands at least `above` times a positive
        /// bound above that bound.
        Gapped {
            /// Minimum exact relative gap `(value - bound) / bound` required to open.
            above: ratio::Ratio,
            /// Filter on which finder's incumbents may open the gate.
            by: By,
        },
    }

    impl Gate {
        /// Returns `true` when the gate keeps first-order work closed at `state`'s active level.
        pub fn closed<D: state::Domain<Method = method::Kind> + ledger::Rooted>(
            self,
            state: &state::MipState<D>,
            since: work::Units,
            inherited: Option<value::Value>,
            held: Held,
            started: bool,
        ) -> bool {
            let holds = held.holds(state.value(), started);

            match self {
                Gate::Always => false,
                Gate::Unrooted { after } => {
                    since < after || state.domain().rooted(state.level().id())
                }
                Gate::Unheld => holds,
                Gate::Gapped { .. } => holds && !self.gapped(state, inherited, held, started),
            }
        }

        /// Returns `true` when [`Gate::Gapped`] opens on a held level due to a large relative gap.
        pub fn gapped<D: state::Domain<Method = method::Kind>>(
            self,
            state: &state::MipState<D>,
            inherited: Option<value::Value>,
            held: Held,
            started: bool,
        ) -> bool {
            let Gate::Gapped { above, by } = self else {
                return false;
            };
            if !held.holds(state.value(), started) {
                return false;
            }
            let (Some(value), Some(proof::Proven::Bound(bound))) = (state.value(), state.bound())
            else {
                return false;
            };
            if bound <= value::Value::from(0)
                || inherited == Some(value)
                || !by.admits(state.found_by())
            {
                return false;
            }
            let gap = value
                .saturating_sub(bound)
                .checked_mul(value::Value::from(i128::from(above.denominator().get())));
            let least = bound.checked_mul(value::Value::from(i128::from(above.numerator())));

            match (gap, least) {
                (None, _) => true,
                (Some(_), None) => false,
                (Some(gap), Some(least)) => gap >= least,
            }
        }
    }
}

use milp_core::certificate::proof;
use milp_core::control::{self, job, net, tally, work};
use milp_core::invariant;
use milp_core::lp::structure::opening;
use milp_core::model::{level, value};
use milp_core::space::shared::Shared as _;
use milp_core::space::{self, acceptor, hold, point, record, solution};

use crate::heur::{candidate, evaluator, steered};
use crate::ledger;
use crate::lex::polished;
use crate::member::{self, polish, share};
use crate::portfolio::method;
use crate::state;

/// Whether post-member unsteered constructions are enabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Arm {
    /// Post-member constructions disabled.
    #[default]
    Off,
    /// Run point-free constructions once per level after members finish.
    Unsteered,
}

impl Arm {
    /// Returns `true` when post-member constructions are enabled.
    pub fn on(self) -> bool {
        self != Arm::Off
    }
}

/// One construction chore run during the post-member steered construction pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Chore {
    /// Open columns ranked highest by a relaxed point.
    Open,
    /// Close columns ranked lowest by a relaxed point (or costliest when unsteered).
    Close,
    /// Open columns greedily by unmet row shortfall.
    Shortfall,
    /// Fix integer columns near their relaxed values (or preferred bounds when unsteered).
    Value,
}

impl Chore {
    /// Default execution order for construction chores.
    pub const ALL: [Chore; 4] = [Chore::Shortfall, Chore::Open, Chore::Close, Chore::Value];

    /// Returns the base tracing label for this chore.
    pub fn name(self) -> &'static str {
        match self {
            Chore::Open => "open",
            Chore::Close => "close",
            Chore::Shortfall => "shortfall",
            Chore::Value => "value",
        }
    }

    /// Returns the tracing label for this chore under fill ordering `order`.
    pub fn name_in(self, order: steered::Order) -> &'static str {
        match (order, self) {
            (steered::Order::Cost, _) => self.name(),
            (steered::Order::Tied, Chore::Open) => "open-tied",
            (steered::Order::Tied, Chore::Close) => "close-tied",
            (steered::Order::Tied, Chore::Shortfall) => "shortfall-tied",
            (steered::Order::Tied, Chore::Value) => "value-tied",
            (steered::Order::Pressure(_), Chore::Open) => "open-pressed",
            (steered::Order::Pressure(_), Chore::Close) => "close-pressed",
            (steered::Order::Pressure(_), Chore::Shortfall) => "shortfall-pressed",
            (steered::Order::Pressure(_), Chore::Value) => "value-pressed",
        }
    }

    /// Executes this chore on `ground` with `openers` and optional steering `point` up to `limit`.
    pub fn run(
        self,
        ground: &steered::Ground<'_>,
        openers: &opening::Openers,
        point: Option<&point::Relaxed>,
        limit: u64,
    ) -> (Option<candidate::Candidate>, u64) {
        match self {
            Chore::Open => steered::Open.run(ground, openers, point, limit),
            Chore::Close => steered::Close.run(ground, openers, point, limit),
            Chore::Shortfall => steered::shortfall::Shortfall.run(ground, openers, point, limit),
            Chore::Value => steered::Value.run(ground, point, limit),
        }
    }
}

/// Settings for post-member unsteered/steered primal constructions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Whether the post-member construction pass is enabled (`Off` by default).
    pub arm: Arm,
    /// Caps, ordering, stop rule, and pressure fallback for post-member constructions.
    pub pass: after::After,
    /// Level-state gate keeping the pass idle until opened.
    pub gate: gate::Gate,
    /// Rule determining which incumbents count as held for gating.
    pub held: gate::Held,
}

impl Settings {
    /// Returns `true` when post-member constructions run after portfolio members finish.
    pub fn after(&self) -> bool {
        self.arm.on()
    }
}

/// Whether post-member steered constructions require a lent steering point before running.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Need {
    /// Run point-free constructions even when no steering point was lent.
    #[default]
    Any,
    /// Wait for a steering point of an accepted kind; skip the level at zero cost when none exists.
    Point,
}

/// How steered constructions read whether the active level already holds an incumbent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reading {
    /// Read incumbency directly from the shared state.
    State,
    /// Gate opened due to a large optimality gap; treat only points found here as held.
    Gapped,
    /// Incumbent came from first-point stages and is treated as unheld by the gate.
    Started,
}

impl Reading {
    /// Returns the tracing label for this reading mode.
    pub fn name(self) -> &'static str {
        match self {
            Reading::State => "state",
            Reading::Gapped => "gapped",
            Reading::Started => "started",
        }
    }

    /// Returns `true` when the level counts as holding a point given `value` and points `found`.
    pub fn held<T>(self, value: Option<value::Value>, found: &[T]) -> bool {
        match self {
            Reading::State => value.is_some(),
            Reading::Gapped | Reading::Started => !found.is_empty(),
        }
    }

    /// Formats `made` work into a trace [`tally::Tally`] according to how the gate opened.
    pub fn booked(self, made: polished::Polished) -> tally::Tally {
        match self {
            Reading::State => {
                tally::Tally::charged(made.within()).add(tally::Tally::overran(made.past()))
            }
            Reading::Gapped => tally::Tally::passed(made.total()),
            Reading::Started => {
                tally::Tally::charged(made.within()).add(tally::Tally::passed(made.past()))
            }
        }
    }
}

/// Static configuration for a [`Steered`] post-member construction pass.
#[derive(Clone, Debug)]
pub struct SteeredConfig {
    /// Steering point kinds accepted by this pass in preference order.
    pub order: Vec<member::SteerKind>,
    /// Whether a lent steering point is required.
    pub need: Need,
    /// Gate controlling on which levels steered constructions run.
    pub gate: gate::Gate,
    /// Which incumbents count as held for gating.
    pub held: gate::Held,
    /// Reading caps, chore order, stopping, and pressure-fallback settings.
    pub pass: after::After,
    /// Deterministic work weights.
    pub weights: work::Weights,
    /// Cooperative safety net checked between chores.
    pub net: net::SafetyNet,
}

/// Whether the active level's incumbent originated from the first-point stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IncumbentOrigin {
    /// Produced by the first-point stages before portfolio slices began.
    FirstPoint,
    /// Produced by another member or pass, or absent.
    Other,
}

impl IncumbentOrigin {
    /// Returns `true` when the incumbent came from the first-point stages.
    pub fn is_first_point(self) -> bool {
        self == IncumbentOrigin::FirstPoint
    }
}

/// Level-opening context handed to [`Steered::polish`].
#[derive(Clone, Copy, Debug)]
pub struct PolishContext {
    /// Work spent at the active level so far.
    pub spent: work::Units,
    /// Incumbent value when the level opened, if any.
    pub inherited: Option<value::Value>,
    /// Whether the current incumbent was found by the first-point stages.
    pub origin: IncumbentOrigin,
}

/// Budget bounds handed to [`Steered::polish`].
#[derive(Clone, Copy, Debug)]
pub struct PolishBudget {
    /// Remaining session budget available before work counts as past-share.
    pub left: work::Units,
    /// Remaining past-share work allowance (`u64::MAX` when unbounded).
    pub beyond: work::Units,
}

/// Outcome returned by [`Steered::polish`].
pub struct PolishOutcome<W> {
    /// Whether the pass completed structurally or was truncated by `beyond`.
    pub outcome: polish::PassOutcome,
    /// Work split between within-budget, past-share, and allowance draws.
    pub made: polished::Polished,
    /// Ranked candidate solutions found by steered constructions.
    pub solutions: Vec<solution::Solution<W>>,
}

/// Post-member steered construction pass running at most once per `(level, holds)`.
pub struct Steered<'p, A: acceptor::Acceptor> {
    build: member::Build<'p, A>,
    config: SteeredConfig,
    ran: Option<HoldKey>,
}

impl<'p, A: acceptor::Acceptor + hold::HoldLowering + space::Space> Steered<'p, A> {
    // Below three readings of the problem's entries a construction only hits its cap.
    const LEAST: u64 = 3;

    /// Creates a steered construction pass from its problem builder and [`SteeredConfig`].
    pub fn new(build: member::Build<'p, A>, config: SteeredConfig) -> Steered<'p, A> {
        Steered {
            build,
            config,
            ran: None,
        }
    }

    /// Returns `true` if `state` reads as holding no incumbent under the pass's [`gate::Held`] rule.
    pub fn unheld<D: state::Domain>(
        &self,
        state: &state::MipState<D>,
        origin: IncumbentOrigin,
    ) -> bool {
        !self
            .config
            .held
            .holds(state.value(), origin.is_first_point())
    }

    /// Runs steered constructions at `state`'s active level, returning polish work spent,
    /// truncation status, and unoffered candidate solutions sorted best-first.
    pub fn polish<D>(
        &mut self,
        state: &mut state::MipState<D>,
        share: &mut share::Share,
        lent: &[member::Steer],
        context: PolishContext,
        budget: PolishBudget,
    ) -> Result<PolishOutcome<A::Witness>, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness> + ledger::Rooted,
    {
        let met = match (state.bound(), state.value()) {
            (Some(proof::Proven::Bound(bound)), Some(value)) => bound >= value,
            (Some(proof::Proven::Infeasible), _) => true,
            (Some(proof::Proven::Bound(_)) | None, _) => false,
        };
        let key = HoldKey {
            level: state.level().id(),
            held: state.held().to_vec(),
        };
        let steer = self
            .config
            .order
            .iter()
            .find_map(|kind| lent.iter().find(|steer| steer.kind() == *kind));
        let unsteered = self.config.need == Need::Point && steer.is_none();
        let started = context.origin.is_first_point();
        let closed = self.config.gate.closed(
            state,
            context.spent,
            context.inherited,
            self.config.held,
            started,
        );
        let reopened = state.value().is_some() && self.unheld(state, context.origin);
        let reading = match (
            self.config
                .gate
                .gapped(state, context.inherited, self.config.held, started),
            reopened,
        ) {
            (true, _) => Reading::Gapped,
            (false, true) => Reading::Started,
            (false, false) => Reading::State,
        };
        let left = match reading {
            Reading::Gapped => work::Units::new(0),
            Reading::State | Reading::Started => budget.left,
        };
        let spent_out = budget.beyond.get() == 0;
        let ran = self.ran.as_ref() == Some(&key);
        if met || unsteered || closed || ran || self.config.net.fired() {
            let by_start = started
                && !self.config.gate.closed(
                    state,
                    context.spent,
                    context.inherited,
                    gate::Held::Unstarted,
                    true,
                );
            if closed
                && by_start
                && !(met || unsteered || spent_out || ran || self.config.net.fired())
            {
                milp_core::space::record::Recorder::event(
                    state.domain_mut(),
                    record::Event::Gated(record::Constructed::Steered),
                );
            }
            return Ok(PolishOutcome {
                outcome: polish::PassOutcome::Completed(work::Units::new(0)),
                made: polished::Polished::default(),
                solutions: Vec::new(),
            });
        }
        if spent_out {
            return Ok(PolishOutcome {
                outcome: polish::PassOutcome::ExhaustedPast(work::Units::new(0)),
                made: polished::Polished::default(),
                solutions: Vec::new(),
            });
        }
        self.ran = Some(key);

        let span = tracing::info_span!(
            "polish",
            work = tracing::field::Empty,
            pass = "steered",
            from = "ground",
            gate = reading.name(),
            found = state.found_by().map_or("none", method::Kind::name),
            proved = state.proved_by().map_or("none", method::Kind::name),
            touched = tracing::field::Empty,
            kept = tracing::field::Empty,
        );
        let effective = PolishBudget {
            left,
            beyond: budget.beyond,
        };
        let outcome =
            span.in_scope(|| self.pass(state, share, steer, reading, context.spent, effective))?;
        span.record("work", outcome.made.total().get());
        state.charge(outcome.made.total());

        Ok(outcome)
    }

    fn bought(&self, spent: work::Units) -> u64 {
        match self.config.pass.share {
            Some(share) => self.buys(spent.portion(
                u64::from(share.numerator()),
                u64::from(share.denominator().get()),
            )),
            None => u64::MAX,
        }
    }

    fn buys(&self, units: work::Units) -> u64 {
        units.get().saturating_mul(64) / u64::from(self.config.weights.polish_per_64.max(1))
    }

    fn pass<D>(
        &mut self,
        state: &mut state::MipState<D>,
        share: &mut share::Share,
        steer: Option<&member::Steer>,
        reading: Reading,
        spent: work::Units,
        budget: PolishBudget,
    ) -> Result<PolishOutcome<A::Witness>, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let Some((mip, acceptor, read)) = (self.build)()? else {
            return Ok(PolishOutcome {
                outcome: polish::PassOutcome::Completed(work::Units::new(0)),
                made: polished::Polished::default(),
                solutions: Vec::new(),
            });
        };
        let level = state.level().id();
        let (caps, lowering) = member::Lowered::of(&mip, &acceptor, state, self.config.weights)?;
        let (rows, columns) = (caps.rows, caps.columns);
        let formed = self.config.weights.read(read).add(lowering);
        let nonzeros: usize = mip.rows().iter().map(|(_, row)| row.terms().len()).sum();
        let entries = u64::try_from(nonzeros).unwrap_or(u64::MAX);
        let least = entries.saturating_mul(Self::LEAST);
        // Structural entry cap is computed solely from problem structure and level work spent;
        // `budget.beyond` only truncates execution as a strict prefix and halts subsequent passes.
        let room = budget.beyond.less(formed);
        let structural_limit = entries
            .saturating_mul(self.config.pass.readings)
            .min(self.config.pass.entries.unwrap_or(u64::MAX))
            .min(self.bought(spent));
        if structural_limit < least {
            let made = polished::Polished::split(formed, budget.left);
            milp_core::space::shared::Shared::count(
                state,
                tally::Tally::read(read).add(reading.booked(made)),
            );
            return Ok(PolishOutcome {
                outcome: polish::PassOutcome::Completed(made.total()),
                made,
                solutions: Vec::new(),
            });
        }
        if self.buys(room) < least {
            let made = polished::Polished::split(formed, budget.left);
            milp_core::space::shared::Shared::count(
                state,
                tally::Tally::read(read).add(reading.booked(made)),
            );
            return Ok(PolishOutcome {
                outcome: polish::PassOutcome::ExhaustedPast(made.total()),
                made,
                solutions: Vec::new(),
            });
        }
        let openers = share.openers(&mip, level, state.held(), &columns);
        let ground = steered::Ground::new(&mip, level, (rows, columns), Vec::new());
        let point = steer.map(member::Steer::point);
        let mut touched = openers.read();
        let mut found = Vec::new();
        let mut meter = work::Meter::default();
        let mut pace = job::Pace::new(
            state.job(),
            control::Point::Polish,
            work::Grain::new(work::Units::new(0), work::Units::new(0)),
        );
        let chores: Vec<Chore> = self
            .config
            .pass
            .order
            .chores()
            .into_iter()
            .filter(|chore| point.is_some() || *chore != Chore::Open)
            .collect();
        let grounds: Vec<(steered::Order, steered::Ground<'_>)> =
            std::iter::once((steered::Order::Cost, ground.clone()))
                .chain(
                    self.config
                        .pass
                        .fallback
                        .rounds()
                        .into_iter()
                        .map(|(order, backtracks)| {
                            (order, ground.clone().ordered(order, backtracks))
                        }),
                )
                .collect();
        let steps = grounds
            .iter()
            .enumerate()
            .flat_map(|(round, (order, ground))| {
                chores
                    .iter()
                    .map(move |chore| (round, *order, ground, *chore))
            });
        let mut exhausted_past = false;
        for (round, order, ground, chore) in steps {
            let holds = reading.held(state.value(), &found);
            if round > 0 && (holds || !found.is_empty()) {
                break;
            }
            if self.config.net.fired() || pace.did() != job::Verdict::Go {
                break;
            }
            if !self.config.pass.order.runs(chore, holds) {
                continue;
            }
            let held = self.buys(
                room.less(self.config.weights.polish(touched))
                    .less(meter.spent()),
            );
            if held < least {
                exhausted_past = true;
                break;
            }
            let limit = structural_limit.min(held);
            let span = tracing::info_span!(
                "construction",
                pass = "steered",
                from = chore.name_in(order),
                touched = tracing::field::Empty,
                kept = tracing::field::Empty,
            );
            let _entered = span.enter();
            let metered = meter.spent();
            let (candidate, read) = chore.run(ground, &openers, point, limit);
            pace.meter(tally::Tally::polished(read));
            touched = touched.saturating_add(read);
            span.record("touched", read);
            let truncated = limit < structural_limit && read >= limit;
            let solution = candidate.and_then(|candidate| {
                evaluator::Evaluator
                    .evaluate(
                        candidate,
                        &mip,
                        &space::Identity,
                        &acceptor,
                        None,
                        &mut meter,
                    )
                    .ok()
                    .and_then(|solution| solution.outward(&acceptor))
            });
            let work = self
                .config
                .weights
                .polish(read)
                .add(meter.spent().less(metered));
            let Some(solution) = solution else {
                span.record("kept", false);
                milp_core::space::record::Recorder::event(
                    state.domain_mut(),
                    record::Event::Constructed {
                        by: record::Constructed::Steered,
                        offered: None,
                        points: 0,
                        work,
                    },
                );
                if truncated {
                    exhausted_past = true;
                    break;
                }
                continue;
            };
            span.record("kept", true);
            match (holds, reading, self.config.pass.stop) {
                (true, _, after::Stop::Rival) => {
                    found.push(solution);
                    if truncated {
                        exhausted_past = true;
                    }
                    break;
                }
                (true, _, _) => found.push(solution),
                (
                    false,
                    Reading::Gapped | Reading::Started,
                    after::Stop::Never | after::Stop::Rival,
                ) => found.push(solution),
                (false, Reading::State, after::Stop::Never | after::Stop::Rival) => {
                    state.advancing(method::Kind::Construction);
                    let offered = milp_core::space::shared::Shared::offer(state, solution);
                    milp_core::space::record::Recorder::event(
                        state.domain_mut(),
                        record::Event::Constructed {
                            by: record::Constructed::Steered,
                            offered: Some(offered),
                            points: 1,
                            work,
                        },
                    );
                }
                (false, _, after::Stop::Point) => {
                    let ranked = state
                        .domain()
                        .rank(solution.proof().witness(), level)
                        .is_some();
                    if ranked {
                        found.push(solution);
                        if truncated {
                            exhausted_past = true;
                        }
                        break;
                    }
                }
            }
            if truncated {
                exhausted_past = true;
                break;
            }
        }
        let span = tracing::Span::current();
        span.record("touched", touched);
        span.record("kept", !found.is_empty());
        let mut ranked: Vec<_> = found
            .into_iter()
            .map(|solution| {
                let value = state
                    .domain()
                    .rank(solution.proof().witness(), level)
                    .map(|rank| state.domain().value(&rank));
                (value.is_none(), value, solution)
            })
            .collect();
        ranked.sort_by_key(|(none, value, _)| (*none, *value));
        let made = polished::Polished::split(
            self.config
                .weights
                .polish(touched)
                .add(meter.spent())
                .add(formed),
            budget.left,
        );
        milp_core::space::shared::Shared::count(
            state,
            meter
                .tally()
                .add(tally::Tally::read(read))
                .add(tally::Tally::polished(touched))
                .add(reading.booked(made)),
        );
        let outcome = match exhausted_past {
            true => polish::PassOutcome::ExhaustedPast(made.total()),
            false => polish::PassOutcome::Completed(made.total()),
        };

        Ok(PolishOutcome {
            outcome,
            made,
            solutions: ranked
                .into_iter()
                .map(|(_, _, solution)| solution)
                .collect(),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct HoldKey {
    level: level::Id,
    held: Vec<hold::Hold>,
}

#[cfg(test)]
mod tests {
    use milp_core::control::work;

    use crate::lex::polished;
    use crate::member::steered;

    #[test]
    fn reading_booked_routes_within_and_past_shares_by_mode() {
        let made = polished::Polished::split(work::Units::new(10), work::Units::new(4));

        let state = steered::Reading::State.booked(made);
        assert_eq!(state.setup(), work::Units::new(4));
        assert_eq!(state.overrun(), work::Units::new(6));
        assert_eq!(state.past(), work::Units::new(0));

        let gapped = steered::Reading::Gapped.booked(made);
        assert_eq!(gapped.setup(), work::Units::new(0));
        assert_eq!(gapped.overrun(), work::Units::new(0));
        assert_eq!(gapped.past(), work::Units::new(10));

        let started = steered::Reading::Started.booked(made);
        assert_eq!(started.setup(), work::Units::new(4));
        assert_eq!(started.overrun(), work::Units::new(0));
        assert_eq!(started.past(), work::Units::new(6));
    }
}
