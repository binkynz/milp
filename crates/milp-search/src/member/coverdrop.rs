//! Post-member open-and-close cover-drop move over the incumbent or rival candidates.

use std::time::Instant;

use milp_core::certificate::proof;
use milp_core::control::{net, tally, work};
use milp_core::invariant;
use milp_core::model::{level, value};
use milp_core::space::shared::Shared as _;
use milp_core::space::{self, acceptor, hold, point, record, solution};

use crate::heur::{completion, evaluator, improvement};
use crate::member::{self, opendrop, polish, share, start};
use crate::portfolio::method;
use crate::state;

/// Rival candidate and steering context passed to [`CoverDrop::polish_from`].
pub struct RivalMove<'a, W> {
    /// Starting rival solution to move from.
    pub rival: &'a solution::Solution<W>,
    /// Tracing origin label for this rival source.
    pub from: &'static str,
    /// Optional steering point ordering column closes.
    pub steer: Option<&'a member::Steer>,
}

/// Post-member open-and-close cover-drop pass over a case's formed problem.
///
/// Opens one opening column and closes others ordered by the lent steering point, running at most
/// once per `(level, holds, incumbent_value)` (or `(level, holds, rival_source)`) and optionally
/// recording where the incumbent was left for a trailing [`opendrop::OpenDrop`] pass.
pub struct CoverDrop<'p, A: acceptor::Acceptor> {
    build: member::Build<'p, A>,
    config: CoverDropConfig,
    memory: CoverDropState,
}

impl<'p, A: acceptor::Acceptor + hold::HoldLowering + space::Space> CoverDrop<'p, A> {
    /// Creates a cover-drop pass with default polish reading limits.
    pub fn new(
        build: member::Build<'p, A>,
        weights: work::Weights,
        grain: work::Units,
        net: net::SafetyNet,
    ) -> CoverDrop<'p, A> {
        CoverDrop {
            build,
            config: CoverDropConfig {
                weights,
                grain,
                net,
                switch: polish::Switch::On,
                readings: polish::Settings::default().move_readings,
                ends: opendrop::Switch::Off,
            },
            memory: CoverDropState::default(),
        }
    }

    /// Enables recording where the incumbent move leaves the incumbent for a downstream drop pass.
    pub fn leaves(self) -> CoverDrop<'p, A> {
        CoverDrop {
            config: CoverDropConfig {
                ends: opendrop::Switch::On,
                ..self.config
            },
            ..self
        }
    }

    /// Applies enablement switch and reading limits from polish `settings`.
    pub fn ruled(self, settings: &polish::Settings) -> CoverDrop<'p, A> {
        CoverDrop {
            config: CoverDropConfig {
                switch: settings.moves,
                readings: settings.move_readings,
                ..self.config
            },
            ..self
        }
    }

    /// Takes the recorded point left by the incumbent move if it matches `(level, held, value)`.
    pub fn left(
        &mut self,
        level: level::Id,
        held: &[hold::Hold],
        value: value::Value,
    ) -> Option<point::Point> {
        self.memory
            .left
            .take()
            .filter(|note| {
                note.level == level && note.held.as_slice() == held && note.value == value
            })
            .map(|note| note.point)
    }

    /// Returns `true` if a recorded point matching `(level, held, value)` is available without taking it.
    pub fn leaves_at(&self, level: level::Id, held: &[hold::Hold], value: value::Value) -> bool {
        self.memory.left.as_ref().is_some_and(|note| {
            note.level == level && note.held.as_slice() == held && note.value == value
        })
    }

    /// Runs the cover-drop move from `state`'s incumbent ordered by `steer` within optional `room`.
    pub fn polish<D>(
        &mut self,
        state: &mut state::MipState<D>,
        share: &mut share::Share,
        steer: Option<&member::Steer>,
        room: Option<work::Units>,
    ) -> Result<work::Units, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let Some(value) = state.value() else {
            return Ok(work::Units::new(0));
        };
        if self.config.switch == polish::Switch::Off {
            return Ok(work::Units::new(0));
        }
        let key = RunKey {
            level: state.level().id(),
            held: state.held().to_vec(),
            value,
        };
        let met = match state.bound() {
            Some(proof::Proven::Bound(bound)) => bound >= value,
            Some(proof::Proven::Infeasible) => true,
            None => false,
        };
        let room = member::Room::new(room);
        if met || self.memory.ran.as_ref() == Some(&key) || room.is_spent() {
            return Ok(work::Units::new(0));
        }
        self.memory.ran = Some(key);

        self.spanned(state, "incumbent", |moving, state| {
            moving.pass(state, share, None, steer, room, |state, solution| {
                member::Rival::new(solution, method::Kind::Improvement).offer(state);
            })
        })
    }

    /// Runs the cover-drop move from a rival candidate within optional `room`, returning work
    /// spent and any evaluator-accepted moved solution unoffered.
    pub fn polish_from<D>(
        &mut self,
        state: &mut state::MipState<D>,
        share: &mut share::Share,
        request: RivalMove<'_, A::Witness>,
        room: Option<work::Units>,
    ) -> Result<(work::Units, Option<solution::Solution<A::Witness>>), invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        if self.config.switch == polish::Switch::Off {
            return Ok((work::Units::new(0), None));
        }
        let mut kept = None;
        let spent = self.spanned(state, request.from, |moving, state| {
            let key = RivalKey {
                level: state.level().id(),
                held: state.held().to_vec(),
                from: request.from,
            };
            let room = member::Room::new(room);
            if moving.memory.rivalled.as_ref() == Some(&key)
                || moving.config.net.fired()
                || room.is_spent()
            {
                return Ok(work::Units::new(0));
            }
            moving.memory.rivalled = Some(key);

            moving.pass(
                state,
                share,
                Some(request.rival),
                request.steer,
                room,
                |_, solution| kept = Some(solution),
            )
        })?;

        Ok((spent, kept))
    }

    fn spanned<D>(
        &mut self,
        state: &mut state::MipState<D>,
        from: &'static str,
        pass: impl FnOnce(&mut Self, &mut state::MipState<D>) -> Result<work::Units, invariant::Error>,
    ) -> Result<work::Units, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let span = tracing::info_span!(
            "polish",
            work = tracing::field::Empty,
            pass = tracing::field::Empty,
            from = tracing::field::Empty,
            touched = tracing::field::Empty,
            kept = tracing::field::Empty,
            start = tracing::field::Empty,
        );
        let spent = span.in_scope(|| pass(self, state))?;
        span.record("work", spent.get());
        span.record("pass", "move");
        span.record("from", from);
        state.charge(spent);

        Ok(spent)
    }

    fn pass<D>(
        &mut self,
        state: &mut state::MipState<D>,
        share: &mut share::Share,
        from: Option<&solution::Solution<A::Witness>>,
        steer: Option<&member::Steer>,
        room: member::Room,
        keep: impl FnOnce(&mut state::MipState<D>, solution::Solution<A::Witness>),
    ) -> Result<work::Units, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let level = state.level().id();
        let opened = Instant::now();
        let Some((mip, acceptor, read)) = (self.build)()? else {
            return Ok(work::Units::new(0));
        };
        let (caps, lowering) = member::Lowered::of(&mip, &acceptor, state, self.config.weights)?;
        let (rows, columns) = (caps.rows, caps.columns);
        let layout = share.layout(&mip, level, state.held(), &rows, &columns);
        let (completion, source) =
            match start::Start::of(state, share, &layout, &acceptor, &rows, from, u64::MAX) {
                Some((completed, source)) => (Some(completed), source),
                None => (None, work::Source::Unread),
            };
        let completing = completion
            .as_ref()
            .map_or(0, completion::Completed::touched);
        let prepared = completion
            .as_ref()
            .map_or(0, completion::Completed::prepared);
        let origin = completion.as_ref().and_then(completion::Completed::point);
        let steering = steer.map(member::Steer::point);
        let again = from.is_none()
            && self.memory.barren.as_ref().is_some_and(|barren| {
                barren.level == level
                    && barren.held.as_slice() == state.held()
                    && origin == Some(&barren.start)
                    && barren.steering.as_ref() == steering
            });
        if again {
            let formed = self.config.weights.read(read).add(lowering);
            milp_core::space::shared::Shared::count(
                state,
                tally::Tally::read(read).add(tally::Tally::charged(formed)),
            );
            start::Start::note::<()>(completion.as_ref(), None, None);
            return Ok(formed.add(start::Start::idle(
                state,
                self.config.weights,
                start::IdleCompletion {
                    source,
                    touched: completing,
                    prepared,
                },
            )));
        }
        let begun = match from {
            Some(_) => origin.cloned(),
            None => None,
        };
        let leaving = match (from, self.config.ends) {
            (None, opendrop::Switch::On) => origin.cloned(),
            (Some(_), _) | (None, opendrop::Switch::Off) => None,
        };
        let openers = share.openers(&mip, level, state.held(), &columns);
        let (completing, fixed) = self.config.weights.completion(source, completing);
        let detected = openers.read().saturating_add(completing);
        let gated = origin.filter(|_| !openers.openers().is_empty());
        let started = origin.and_then(|point| {
            crate::heur::coverdrop::CoverDrop::new(layout, level, openers, point, steering)
        });
        start::Start::note(completion.as_ref(), gated, started.as_ref());
        let formed = self.config.weights.read(read).add(lowering);
        milp_core::space::shared::Shared::count(
            state,
            tally::Tally::read(read).add(tally::Tally::charged(formed)),
        );
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(opened.elapsed()),
        );
        let Some(mut moving) = started else {
            let span = tracing::Span::current();
            span.record("touched", detected);
            span.record("kept", false);
            let detecting = self.config.weights.polish(detected).add(fixed);
            milp_core::space::shared::Shared::count(
                state,
                tally::Tally::polished(detected)
                    .add(tally::Tally::priced(tally::Priced::completion(source)))
                    .add(tally::Tally::apart(tally::Apart::completion(
                        source, prepared,
                    )))
                    .add(tally::Tally::improved(detecting)),
            );
            return Ok(formed.add(detecting));
        };
        let nonzeros: usize = mip.rows().iter().map(|(_, row)| row.terms().len()).sum();
        let limit = room.limit(
            u64::try_from(nonzeros)
                .unwrap_or(u64::MAX)
                .saturating_mul(self.config.readings),
            self.config.weights,
            formed.add(fixed),
            completing,
        );
        let piece = self
            .config
            .grain
            .get()
            .saturating_mul(64)
            .div_ceil(u64::from(self.config.weights.polish_per_64).max(1))
            .max(1);
        loop {
            let took = Instant::now();
            let reach = moving.touched().saturating_add(piece).min(limit);
            let stride = moving.advance(reach, improvement::Until::Limit);
            milp_core::space::record::Recorder::time(
                state.domain_mut(),
                record::Span::Action(took.elapsed()),
            );
            if stride == improvement::Stride::Exhausted
                || moving.touched() >= limit
                || self.config.net.fired()
            {
                break;
            }
        }
        let took = Instant::now();
        let mut meter = work::Meter::default();
        let mut kept = false;
        let taken = moving.take();
        let ended = match (&taken, &leaving) {
            (Some(crate::heur::candidate::Candidate::Complete(point)), Some(_)) => {
                Some(point.clone())
            }
            _ => None,
        };
        let before = state.value();
        if let Some(candidate) = taken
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
            keep(state, solution);
            kept = true;
        }
        if from.is_none() && self.config.ends == opendrop::Switch::On {
            self.memory.left = match (leaving, state.value()) {
                (Some(start), Some(value)) if Some(value) == before => Some(LeftPoint {
                    level,
                    held: state.held().to_vec(),
                    value,
                    point: start,
                }),
                (Some(_), Some(value)) if before.is_some_and(|before| value < before) => {
                    ended.map(|point| LeftPoint {
                        level,
                        held: state.held().to_vec(),
                        value,
                        point,
                    })
                }
                (Some(_) | None, _) => None,
            };
        }
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(took.elapsed()),
        );
        let touched = moving.touched().saturating_add(completing);
        let span = tracing::Span::current();
        span.record("touched", touched);
        span.record("kept", kept);
        if !kept && let Some(start) = begun {
            self.memory.barren = Some(BarrenRun {
                level,
                held: state.held().to_vec(),
                start,
                steering: steering.cloned(),
            });
        }
        let spent = self
            .config
            .weights
            .polish(touched)
            .add(fixed)
            .add(meter.spent());
        milp_core::space::shared::Shared::count(
            state,
            meter
                .tally()
                .add(tally::Tally::polished(touched))
                .add(tally::Tally::priced(tally::Priced::completion(source)))
                .add(tally::Tally::apart(tally::Apart::completion(
                    source, prepared,
                )))
                .add(tally::Tally::improved(spent)),
        );

        Ok(spent.add(formed))
    }
}

#[derive(Clone, Copy, Debug)]
struct CoverDropConfig {
    weights: work::Weights,
    grain: work::Units,
    net: net::SafetyNet,
    switch: polish::Switch,
    readings: u64,
    ends: opendrop::Switch,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RunKey {
    level: level::Id,
    held: Vec<hold::Hold>,
    value: value::Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RivalKey {
    level: level::Id,
    held: Vec<hold::Hold>,
    from: &'static str,
}

struct LeftPoint {
    level: level::Id,
    held: Vec<hold::Hold>,
    value: value::Value,
    point: point::Point,
}

struct BarrenRun {
    level: level::Id,
    held: Vec<hold::Hold>,
    start: point::Point,
    steering: Option<point::Relaxed>,
}

#[derive(Default)]
struct CoverDropState {
    ran: Option<RunKey>,
    rivalled: Option<RivalKey>,
    barren: Option<BarrenRun>,
    left: Option<LeftPoint>,
}
