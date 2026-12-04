//! Read-only level watchers, progress-log adapters, and split-component snapshots.

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::model::{level, value};
use milp_core::space::{self, acceptor, hold};

use crate::ledger::{self, kept};
use crate::lex::levels;
use crate::lex::{self, component, levels as lex_levels};
use crate::portfolio;
use crate::portfolio::method;
use crate::report::{self, log};
use crate::{settings, state};

/// Read-only watcher notified at level and component boundaries during a session run.
pub trait Watch<C> {
    /// Called before any component switches to the level at plan `index`.
    fn start(&mut self, index: usize, components: &[C]);

    /// Called just before component `index` begins running at the active level.
    fn running(&mut self, index: usize);

    /// Called after component `index` finishes its pass at the active level.
    fn ran(&mut self, index: usize, component: &C);

    /// Called after every component has finished running the active level.
    fn end(&mut self, components: &[C]);
}

/// Optimization sense in which the caller displays a level's objective value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sense {
    /// Display values directly in the minimized sense.
    Minimize,
    /// Negate minimized values for a caller maximizing the level.
    Maximize,
}

impl Sense {
    /// Returns `+1` for [`Sense::Minimize`] and `-1` for [`Sense::Maximize`].
    pub fn sign(self) -> i128 {
        match self {
            Sense::Minimize => 1,
            Sense::Maximize => -1,
        }
    }
}

/// Display framing for one session level in a progress log.
///
/// Maps minimized combined component values into caller-facing coordinates by adding `offset` and
/// applying [`Sense::sign`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    level: level::Id,
    combine: lex::Combination,
    sense: Sense,
    offset: i128,
}

impl Frame {
    /// Creates a display frame for `level` with its combination mode, caller sense, and constant offset.
    pub fn new(level: level::Id, combine: lex::Combination, sense: Sense, offset: i128) -> Frame {
        Frame {
            level,
            combine,
            sense,
            offset,
        }
    }

    /// Returns the component problem's [`level::Id`] for this frame.
    pub fn level(&self) -> level::Id {
        self.level
    }

    /// Returns how the level combines across components.
    pub fn combine(&self) -> lex::Combination {
        self.combine
    }

    /// Formats a combined minimized `value` into the caller's offset and sense.
    pub fn shown(&self, value: i128) -> i128 {
        self.sense
            .sign()
            .saturating_mul(value.saturating_add(self.offset))
    }
}

/// Component value or bound reading paired with its participation flag for `Max` levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelReading {
    /// Objective value or dual bound in the minimized sense.
    pub value: value::Value,
    /// Whether the incumbent participates in a `Max` level combination.
    pub participation: levels::Participation,
}

impl LevelReading {
    /// Returns this reading as a `(value, participation)` pair.
    pub fn into_pair(self) -> (value::Value, levels::Participation) {
        (self.value, self.participation)
    }
}

/// Read-only snapshot of one component's progress at the active level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    value: Option<LevelReading>,
    bound: Option<LevelReading>,
    nodes: u64,
    spent: work::Units,
    open: Option<u64>,
}

impl Reading {
    /// Reads a component that has already switched to the active level.
    pub fn ran<'p, A, D>(component: &component::Component<'p, A, D>) -> Reading
    where
        A: acceptor::Acceptor + hold::HoldLowering + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
    {
        Reading::state(component.case().shared())
    }

    /// Reads a single component's shared state at the active level.
    pub fn state<D: ledger::Hook>(shared: &state::MipState<kept::Kept<D>>) -> Reading {
        let incumbent = shared.incumbent();
        let hook = shared.domain().hook();
        let participation = incumbent.map_or(levels::Participation::Idle, |incumbent| {
            ledger::Hook::participation(hook, incumbent.witness())
        });
        let value = incumbent.map(|incumbent| ledger::Hook::value(hook, incumbent.rank()));
        let bound = match (shared.bound(), value) {
            (Some(proof::Proven::Bound(bound)), Some(value)) => Some(bound.min(value)),
            (Some(proof::Proven::Bound(bound)), None) => Some(bound),
            _ => None,
        };

        Reading {
            value: value.map(|value| LevelReading {
                value,
                participation,
            }),
            bound: bound.map(|value| LevelReading {
                value,
                participation,
            }),
            nodes: shared.domain().ledger().counters().nodes(),
            spent: shared.spent(),
            open: shared.domain().ledger().open(),
        }
    }

    /// Reads a component ahead of switching to `level`, ranking its current incumbent there with no bound.
    pub fn ahead<'p, A, D>(component: &component::Component<'p, A, D>, level: level::Id) -> Reading
    where
        A: acceptor::Acceptor + hold::HoldLowering + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
    {
        let states = component.states();
        let value = states
            .iter()
            .filter_map(|shared| {
                let incumbent = shared.incumbent()?;
                let rank = state::Domain::rank(shared.domain(), incumbent.witness(), level)?;
                let hook = shared.domain().hook();
                let value = ledger::Hook::value(hook, &rank);
                let participation = ledger::Hook::participation(hook, incumbent.witness());
                Some((
                    rank,
                    LevelReading {
                        value,
                        participation,
                    },
                ))
            })
            .min_by(|left, right| left.0.cmp(&right.0))
            .map(|(_, reading)| reading);

        Reading {
            value,
            bound: None,
            nodes: states
                .iter()
                .map(|shared| shared.domain().ledger().counters().nodes())
                .fold(0, u64::saturating_add),
            spent: component.spent(),
            open: None,
        }
    }

    /// Returns the component's incumbent value and participation at the active level.
    pub fn value(&self) -> Option<(value::Value, levels::Participation)> {
        self.value.map(LevelReading::into_pair)
    }

    /// Returns the component's dual bound and participation at the active level.
    pub fn bound(&self) -> Option<(value::Value, levels::Participation)> {
        self.bound.map(LevelReading::into_pair)
    }

    /// Returns total branch-and-bound nodes solved by this component.
    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    /// Returns total deterministic work spent by this component.
    pub fn spent(&self) -> work::Units {
        self.spent
    }

    /// Returns open search nodes remaining, if reported by the search member.
    pub fn open(&self) -> Option<u64> {
        self.open
    }
}

/// Progress-log [`Watch`] and [`lex::Observer`] recording slice-level observations and method totals.
#[derive(Clone, Debug)]
pub struct Logged {
    log: log::Log,
    methods: Vec<(method::Kind, report::Method)>,
    entry: work::Units,
    cursor: LevelCursor,
}

impl Logged {
    /// Creates a progress-log watcher with `options`, level display names, and seated methods from `settings`.
    pub fn new(
        options: report::Options,
        levels: Vec<String>,
        _settings: &settings::Settings,
    ) -> Logged {
        Logged {
            log: log::Log::new(options, levels),
            methods: method::Kind::ALL
                .into_iter()
                .filter(|kind| matches!(kind, method::Kind::BranchAndBound))
                .map(|kind| (kind, report::Method::new(kind.name().to_string())))
                .collect(),
            entry: work::Units::new(0),
            cursor: LevelCursor::default(),
        }
    }

    /// Sets the per-level display [`Frame`]s indexed by plan position; `None` entries skip logging.
    pub fn framed(&mut self, frames: Vec<Option<Frame>>) {
        self.cursor.frames = frames;
    }

    /// Sets the pre-session entry work counted on every emitted progress line.
    pub fn entered(&mut self, work: work::Units) {
        self.entry = work;
    }

    /// Returns the accumulated progress [`log::Log`].
    pub fn log(&self) -> &log::Log {
        &self.log
    }

    /// Returns per-method slice counts and work totals recorded during the session.
    pub fn methods(&self) -> Vec<report::Method> {
        self.methods
            .iter()
            .map(|(_, method)| method.clone())
            .collect()
    }

    fn read(&mut self, reading: Reading) {
        if let Some(kept) = self.cursor.readings.get_mut(self.cursor.running) {
            *kept = reading;
        }
        if let Some(observation) = self.observation() {
            self.log.slice(observation);
        }
    }

    fn observation(&self) -> Option<report::Observation> {
        let frame = self.cursor.frame?;
        let values: Option<Vec<_>> = self.cursor.readings.iter().map(Reading::value).collect();
        let bounds: Option<Vec<_>> = self.cursor.readings.iter().map(Reading::bound).collect();
        let combined = |readings: Option<Vec<_>>| {
            readings
                .and_then(|readings| {
                    lex_levels::Levels::driver(frame.combine(), readings).combined()
                })
                .and_then(value::Value::integral)
                .map(|value| frame.shown(value))
        };

        Some(report::Observation {
            level: frame.level(),
            work: self
                .cursor
                .readings
                .iter()
                .fold(self.entry, |work, reading| work.add(reading.spent())),
            nodes: self.cursor.readings.iter().fold(0, |nodes: u64, reading| {
                nodes.saturating_add(reading.nodes())
            }),
            open: self
                .cursor
                .readings
                .iter()
                .filter_map(Reading::open)
                .reduce(u64::saturating_add),
            incumbent: combined(values),
            bound: combined(bounds),
        })
    }
}

impl<'p, A, D> Watch<component::Component<'p, A, D>> for Logged
where
    A: acceptor::Acceptor + hold::HoldLowering + space::Space,
    D: ledger::Hook<Witness = A::Witness>,
{
    fn start(&mut self, index: usize, components: &[component::Component<'p, A, D>]) {
        let Some(frame) = self.cursor.frames.get(index).copied().flatten() else {
            return;
        };
        self.cursor.frame = Some(frame);
        self.cursor.readings = components
            .iter()
            .map(|component| Reading::ahead(component, frame.level()))
            .collect();
        if let Some(observation) = self.observation() {
            self.log.start(observation);
        }
    }

    fn running(&mut self, index: usize) {
        self.cursor.running = index;
    }

    fn ran(&mut self, index: usize, component: &component::Component<'p, A, D>) {
        if let Some(kept) = self.cursor.readings.get_mut(index) {
            *kept = Reading::ran(component);
        }
    }

    fn end(&mut self, components: &[component::Component<'p, A, D>]) {
        self.cursor.readings = components.iter().map(Reading::ran).collect();
        if let Some(observation) = self.observation() {
            self.log.end(observation);
        }
    }
}

impl<D: ledger::Hook> lex::Observer<D> for Logged {
    fn slice(
        &mut self,
        shared: &state::MipState<kept::Kept<D>>,
        given: portfolio::Given<method::Kind>,
    ) {
        lex::Observer::<D>::given(self, given);
        self.read(Reading::state(shared));
    }

    fn given(&mut self, given: portfolio::Given<method::Kind>) {
        if let Some((_, kept)) = self
            .methods
            .iter_mut()
            .find(|(kind, _)| *kind == given.name)
        {
            *kept = kept.clone().given(given.spent);
        }
    }
}

#[derive(Clone, Debug, Default)]
struct LevelCursor {
    frames: Vec<Option<Frame>>,
    frame: Option<Frame>,
    readings: Vec<Reading>,
    running: usize,
}
