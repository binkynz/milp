//! Trailing open-drop pass over the post-move incumbent.

use std::time::Instant;

use milp_core::certificate::proof;
use milp_core::control::{net, tally, work};
use milp_core::invariant;
use milp_core::model::{level, value};
use milp_core::space::shared::Shared as _;
use milp_core::space::{self, acceptor, hold, point, record};

use crate::heur::{evaluator, opendrop};
use crate::member::{self, coverdrop, share, start};
use crate::portfolio::method;
use crate::state;

/// Whether the trailing open-drop pass is enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Switch {
    /// Open-drop pass runs after the cover-drop and steered passes.
    On,
    /// Open-drop pass is disabled.
    Off,
}

/// Whether the second run of open-drop executes when its starting point matches the first run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Repeat {
    /// Run the second drop pass unconditionally when triggered.
    Run,
    /// Skip the second drop pass when it would start from the exact same incumbent point.
    Skipped,
}

/// Configuration for the trailing [`OpenDrop`] pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Whether the pass is enabled.
    pub switch: Switch,
    /// Reading limit in multiples of problem nonzeros.
    pub readings: u64,
    /// Maximum width of a cover row routed through during a drop move.
    pub dense: u64,
    /// Acceptance criterion specifying which objective values a drop must lower.
    pub keep: opendrop::Keep,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            switch: Switch::Off,
            readings: 8,
            dense: 256,
            keep: opendrop::Keep::Own,
        }
    }
}

impl Settings {
    /// Returns `true` when the open-drop pass is enabled.
    pub fn on(&self) -> bool {
        self.switch == Switch::On
    }
}

/// Records the starting context of the first open-drop pass at a level so [`Repeat::Skipped`]
/// can avoid repeating an identical pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Started {
    level: level::Id,
    held: Vec<hold::Hold>,
    value: value::Value,
    point: Option<point::Point>,
}

impl Started {
    /// Records the level, holds, incumbent value, and optional raw incumbent starting point.
    pub fn new(
        level: level::Id,
        held: Vec<hold::Hold>,
        value: value::Value,
        point: Option<point::Point>,
    ) -> Started {
        Started {
            level,
            held,
            value,
            point,
        }
    }

    /// Returns `true` if this start record belongs to `(level, held)`.
    pub fn at(&self, level: level::Id, held: &[hold::Hold]) -> bool {
        self.level == level && self.held.as_slice() == held
    }

    /// Returns `true` if a second run from `incumbent` at `(level, held, value)` would duplicate this run.
    pub fn repeats(
        &self,
        level: level::Id,
        held: &[hold::Hold],
        value: value::Value,
        incumbent: Option<&point::Point>,
    ) -> bool {
        self.at(level, held)
            && self.value == value
            && self.point.is_some()
            && self.point.as_ref() == incumbent
    }
}

/// Trailing open-drop polish pass over a case's formed problem.
pub struct OpenDrop<'p, A: acceptor::Acceptor> {
    build: member::Build<'p, A>,
    settings: Settings,
    weights: work::Weights,
    net: net::SafetyNet,
    ended: Option<Started>,
    again: Option<RunKey>,
}

impl<'p, A: acceptor::Acceptor + hold::HoldLowering + space::Space> OpenDrop<'p, A> {
    /// Creates an open-drop pass from `build`, `settings`, `weights`, and `net`.
    pub fn new(
        build: member::Build<'p, A>,
        settings: Settings,
        weights: work::Weights,
        net: net::SafetyNet,
    ) -> OpenDrop<'p, A> {
        OpenDrop {
            build,
            settings,
            weights,
            net,
            ended: None,
            again: None,
        }
    }

    /// Runs the primary open-drop pass from the post-move incumbent within optional `room`.
    pub fn finish<D>(
        &mut self,
        state: &mut state::MipState<D>,
        share: &mut share::Share,
        moved: &mut coverdrop::CoverDrop<'p, A>,
        room: Option<work::Units>,
    ) -> Result<work::Units, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let Some(value) = state.value() else {
            return Ok(work::Units::new(0));
        };
        let met = match state.bound() {
            Some(proof::Proven::Bound(bound)) => bound >= value,
            Some(proof::Proven::Infeasible) => true,
            None => false,
        };
        let (id, held) = (state.level().id(), state.held().to_vec());
        let room = member::Room::new(room);
        if met
            || self.net.fired()
            || self.ended.as_ref().is_some_and(|ended| ended.at(id, &held))
            || room.is_spent()
        {
            return Ok(work::Units::new(0));
        }
        // The incumbent's point is kept only when the run starts from it, not from the move's.
        let point = match moved.leaves_at(id, &held, value) {
            true => None,
            false => state
                .incumbent()
                .map(|incumbent| incumbent.solution().point().clone()),
        };
        self.ended = Some(Started::new(id, held, value, point));

        self.spanned(state, share, moved, value, "incumbent", room)
    }

    /// Runs the second open-drop pass after a later pass lowered the incumbent value.
    pub fn again<D>(
        &mut self,
        state: &mut state::MipState<D>,
        share: &mut share::Share,
        moved: &mut coverdrop::CoverDrop<'p, A>,
        repeat: Repeat,
        room: Option<work::Units>,
    ) -> Result<work::Units, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let Some(value) = state.value() else {
            return Ok(work::Units::new(0));
        };
        let met = match state.bound() {
            Some(proof::Proven::Bound(bound)) => bound >= value,
            Some(proof::Proven::Infeasible) => true,
            None => false,
        };
        let key = RunKey {
            level: state.level().id(),
            held: state.held().to_vec(),
            value,
        };
        let repeated = repeat == Repeat::Skipped
            && !moved.leaves_at(key.level, &key.held, value)
            && self.ended.as_ref().is_some_and(|ended| {
                ended.repeats(
                    key.level,
                    &key.held,
                    value,
                    state
                        .incumbent()
                        .map(|incumbent| incumbent.solution().point()),
                )
            });
        let room = member::Room::new(room);
        if met
            || self.net.fired()
            || repeated
            || self.again.as_ref() == Some(&key)
            || room.is_spent()
        {
            return Ok(work::Units::new(0));
        }
        self.again = Some(key);

        self.spanned(state, share, moved, value, "again", room)
    }

    fn spanned<D>(
        &mut self,
        state: &mut state::MipState<D>,
        share: &mut share::Share,
        moved: &mut coverdrop::CoverDrop<'p, A>,
        value: value::Value,
        from: &'static str,
        room: member::Room,
    ) -> Result<work::Units, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let span = tracing::info_span!(
            "polish",
            work = tracing::field::Empty,
            pass = "drop",
            from = from,
            touched = tracing::field::Empty,
            kept = tracing::field::Empty,
            start = tracing::field::Empty,
        );
        let spent = span.in_scope(|| self.pass(state, share, moved, value, room))?;
        span.record("work", spent.get());
        state.charge(spent);

        Ok(spent)
    }

    fn pass<D>(
        &mut self,
        state: &mut state::MipState<D>,
        share: &mut share::Share,
        moved: &mut coverdrop::CoverDrop<'p, A>,
        value: value::Value,
        room: member::Room,
    ) -> Result<work::Units, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let level = state.level().id();
        let opened = Instant::now();
        let Some((mip, acceptor, read)) = (self.build)()? else {
            return Ok(work::Units::new(0));
        };
        let (caps, lowering) = member::Lowered::of(&mip, &acceptor, state, self.weights)?;
        let (rows, columns) = (caps.rows, caps.columns);
        let formed = self.weights.read(read).add(lowering);
        milp_core::space::shared::Shared::count(
            state,
            tally::Tally::read(read).add(tally::Tally::charged(formed)),
        );
        let (start, charge) = match (moved.left(level, state.held(), value), state.incumbent()) {
            (Some(point), _) => (Some(point), CompletionCharge::default()),
            (None, None) => (None, CompletionCharge::default()),
            (None, Some(incumbent)) => {
                let layout = share.layout(&mip, level, state.held(), &rows, &columns);
                let (completed, source) = start::Start::point(
                    share,
                    &layout,
                    &acceptor,
                    incumbent.solution(),
                    start::PointRequest {
                        level,
                        limited: &rows,
                        witness: value.integral(),
                        cap: u64::MAX,
                    },
                );
                let checked = completed.point().map(|point| share.admits(&layout, point));
                let (completing, fixed) = self.weights.completion(source, completed.touched());
                let check = checked.map_or(0, |(_, read, kept)| self.weights.checked(kept, read));
                let touched = completing.saturating_add(check);
                let admitted = completed
                    .point()
                    .filter(|_| matches!(checked, Some((true, _, _))));
                start::Start::note(Some(&completed), completed.point(), admitted);

                (
                    admitted.cloned(),
                    CompletionCharge {
                        touched,
                        fixed,
                        priced: tally::Priced::completion(source),
                        apart: tally::Apart::completion(source, completed.prepared()),
                    },
                )
            }
        };
        let nonzeros = u64::try_from(
            mip.rows()
                .iter()
                .map(|(_, row)| row.terms().len())
                .sum::<usize>(),
        )
        .unwrap_or(u64::MAX);
        let built = match (&start, share.cached(&mip, level, state.held())) {
            (None, _) | (Some(_), Some(_)) => 0,
            (Some(_), None) => {
                let openers = share.openers(&mip, level, state.held(), &columns);
                let _ = share.layout(&mip, level, state.held(), &rows, &columns);
                nonzeros.saturating_add(openers.read())
            }
        };
        let drop = opendrop::OpenDrop {
            limit: room.limit(
                nonzeros.saturating_mul(self.settings.readings),
                self.weights,
                formed.add(charge.fixed),
                built.saturating_add(charge.touched),
            ),
            dense: self.settings.dense,
            keep: self.settings.keep,
        };
        let ran = match (start, share.cached(&mip, level, state.held())) {
            (Some(point), Some((layout, openers))) => {
                Some(drop.run(&layout, level, openers, &point))
            }
            (None, _) | (Some(_), None) => None,
        };
        let touched = ran
            .as_ref()
            .map_or(0, opendrop::Ran::touched)
            .saturating_add(built)
            .saturating_add(charge.touched);
        let mut meter = work::Meter::default();
        let mut kept = false;
        if let Some(candidate) = ran.and_then(opendrop::Ran::take)
            && let Ok(evaluated) = evaluator::Evaluator.evaluate(
                candidate,
                &mip,
                &space::Identity,
                &acceptor,
                None,
                &mut meter,
            )
            && let Some(solution) = evaluated.outward(&acceptor)
        {
            member::Rival::new(solution, method::Kind::Improvement).offer(state);
            kept = true;
        }
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(opened.elapsed()),
        );
        let span = tracing::Span::current();
        span.record("touched", touched);
        span.record("kept", kept);
        let spent = self
            .weights
            .polish(touched)
            .add(charge.fixed)
            .add(meter.spent());
        milp_core::space::shared::Shared::count(
            state,
            meter
                .tally()
                .add(tally::Tally::polished(touched))
                .add(tally::Tally::priced(charge.priced))
                .add(tally::Tally::apart(charge.apart))
                .add(tally::Tally::improved(spent)),
        );

        Ok(spent.add(formed))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RunKey {
    level: level::Id,
    held: Vec<hold::Hold>,
    value: value::Value,
}

struct CompletionCharge {
    touched: u64,
    fixed: work::Units,
    priced: tally::Priced,
    apart: tally::Apart,
}

impl Default for CompletionCharge {
    fn default() -> CompletionCharge {
        CompletionCharge {
            touched: 0,
            fixed: work::Units::new(0),
            priced: tally::Priced::default(),
            apart: tally::Apart::default(),
        }
    }
}
