//! Post-member single-column improvement pass over the incumbent or rival candidates.

use std::time::Instant;

use milp_core::certificate::proof;
use milp_core::control::{self, job, net, tally, work};
use milp_core::invariant;
use milp_core::model::{level, value};
use milp_core::space::shared::Shared as _;
use milp_core::space::{self, acceptor, hold, record, solution};

use crate::heur::{completion, evaluator, improvement};
use crate::member::{self, polish, share, start};
use crate::portfolio::method;
use crate::state;

/// Post-member single-column improvement pass over a case's formed problem.
///
/// Runs at most once per `(level, holds, incumbent_value)` on an open level (or once per
/// `(level, holds, source)` for a rival candidate), capped by problem size and optional allowance
/// room.
pub struct Improve<'p, A: acceptor::Acceptor> {
    build: member::Build<'p, A>,
    config: ImproveConfig,
    memory: ImproveState,
}

impl<'p, A: acceptor::Acceptor + hold::HoldLowering + space::Space> Improve<'p, A> {
    // The entries a piece's size under a limit is priced over, so the limit's rounding is small.
    const PROBE: u64 = 1 << 20;

    /// Creates an improvement pass with default polish reading limits.
    pub fn new(
        build: member::Build<'p, A>,
        weights: work::Weights,
        grain: work::Units,
        net: net::SafetyNet,
    ) -> Improve<'p, A> {
        Improve {
            build,
            config: ImproveConfig {
                weights,
                grain,
                net,
                switch: polish::Switch::On,
                readings: polish::Settings::default().improve_readings,
            },
            memory: ImproveState::default(),
        }
    }

    /// Applies enablement switch and reading limits from polish `settings`.
    pub fn ruled(self, settings: &polish::Settings) -> Improve<'p, A> {
        Improve {
            config: ImproveConfig {
                switch: settings.improve,
                readings: settings.improve_readings,
                ..self.config
            },
            ..self
        }
    }

    /// Runs improvement from `state`'s incumbent within optional allowance `room`, returning work spent.
    pub fn polish<D>(
        &mut self,
        state: &mut state::MipState<D>,
        share: &mut share::Share,
        room: Option<work::Units>,
    ) -> Result<work::Units, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        if self.config.switch == polish::Switch::Off {
            return Ok(work::Units::new(0));
        }

        self.spanned(state, "incumbent", |improve, state| {
            improve.improve(state, share, member::Room::new(room))
        })
    }

    /// Runs improvement from a rival `solution` tagged with origin `from` within optional `room`,
    /// returning work spent and any evaluator-accepted improved solution unoffered.
    pub fn polish_from<D>(
        &mut self,
        state: &mut state::MipState<D>,
        share: &mut share::Share,
        rival: &solution::Solution<A::Witness>,
        from: &'static str,
        room: Option<work::Units>,
    ) -> Result<(work::Units, Option<solution::Solution<A::Witness>>), invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        if self.config.switch == polish::Switch::Off {
            return Ok((work::Units::new(0), None));
        }
        let mut kept = None;
        let spent = self.spanned(state, from, |improve, state| {
            let key = RivalKey {
                level: state.level().id(),
                held: state.held().to_vec(),
                from,
            };
            let room = member::Room::new(room);
            if improve.memory.rivalled.as_ref() == Some(&key)
                || improve.config.net.fired()
                || room.is_spent()
            {
                return Ok(work::Units::new(0));
            }
            improve.memory.rivalled = Some(key);

            improve.pass(state, share, Some(rival), room, |_, solution| {
                kept = Some(solution)
            })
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
        span.record("pass", "improvement");
        span.record("from", from);
        state.charge(spent);

        Ok(spent)
    }

    fn improve<D>(
        &mut self,
        state: &mut state::MipState<D>,
        share: &mut share::Share,
        room: member::Room,
    ) -> Result<work::Units, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let Some(value) = state.value() else {
            return Ok(work::Units::new(0));
        };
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
        if met || self.memory.ran.as_ref() == Some(&key) || room.is_spent() {
            return Ok(work::Units::new(0));
        }
        self.memory.ran = Some(key);

        self.pass(state, share, None, room, |state, solution| {
            milp_core::space::shared::Shared::offer(state, solution);
        })
    }

    fn pass<D>(
        &mut self,
        state: &mut state::MipState<D>,
        share: &mut share::Share,
        from: Option<&solution::Solution<A::Witness>>,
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
        let mut pace = job::Pace::new(
            state.job(),
            control::Point::Polish,
            work::Grain::new(self.config.grain, self.config.grain),
        );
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
        pace.meter(
            tally::Tally::polished(self.config.weights.completion(source, completing).0)
                .add(tally::Tally::priced(tally::Priced::completion(source)))
                .add(tally::Tally::apart(tally::Apart::completion(
                    source, prepared,
                ))),
        );
        let origin = completion.as_ref().and_then(completion::Completed::point);
        let started = origin.and_then(|point| improvement::Improvement::new(layout, level, point));
        start::Start::note(completion.as_ref(), origin, started.as_ref());
        let formed = self.config.weights.read(read).add(lowering);
        milp_core::space::shared::Shared::count(
            state,
            tally::Tally::read(read).add(tally::Tally::charged(formed)),
        );
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(opened.elapsed()),
        );
        let Some(mut improving) = started else {
            return Ok(formed.add(start::Start::idle(
                state,
                self.config.weights,
                start::IdleCompletion {
                    source,
                    touched: completing,
                    prepared,
                },
            )));
        };
        state.advancing(method::Kind::Improvement);
        let nonzeros: usize = mip.rows().iter().map(|(_, row)| row.terms().len()).sum();
        let (completed, fixed) = self.config.weights.completion(source, completing);
        let limit = room.limit(
            u64::try_from(nonzeros)
                .unwrap_or(u64::MAX)
                .saturating_mul(self.config.readings),
            self.config.weights,
            formed.add(fixed),
            completed,
        );
        // Entries whose reading, at the passes' weight, comes to about a grain.
        let piece = self
            .config
            .grain
            .get()
            .saturating_mul(64)
            .div_ceil(u64::from(self.config.weights.polish_per_64).max(1))
            .max(1);
        let since = state.job().map(job::Job::mark);
        let piece = piece.min(pace.per_grain(
            tally::Tally::polished(Improve::<A>::PROBE),
            Improve::<A>::PROBE,
        ));
        let mut metered = 0_u64;
        let mut going = pace.did() == job::Verdict::Go;
        while going {
            let took = Instant::now();
            let reach = improving.touched().saturating_add(piece).min(limit);
            let stride = improving.advance(reach, improvement::Until::Limit);
            milp_core::space::record::Recorder::time(
                state.domain_mut(),
                record::Span::Action(took.elapsed()),
            );
            let done = formed
                .add(fixed)
                .add(self.config.weights.polish(improving.touched()));
            pace.meter(tally::Tally::polished(
                improving.touched().saturating_sub(metered),
            ));
            metered = metered.max(improving.touched());
            if stride == improvement::Stride::Exhausted
                || improving.touched() >= limit
                || self.config.net.fired()
                || job::Job::after(state.job(), since, done, control::Point::Polish).is_some()
                || pace.did() != job::Verdict::Go
            {
                going = false;
            }
        }
        let took = Instant::now();
        let mut meter = work::Meter::default();
        let mut kept = false;
        if let Some(candidate) = improving.take()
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
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(took.elapsed()),
        );
        let (completing, fixed) = self.config.weights.completion(source, completing);
        let touched = improving.touched().saturating_add(completing);
        let span = tracing::Span::current();
        span.record("touched", touched);
        span.record("kept", kept);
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
struct ImproveConfig {
    weights: work::Weights,
    grain: work::Units,
    net: net::SafetyNet,
    switch: polish::Switch,
    readings: u64,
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

#[derive(Default)]
struct ImproveState {
    ran: Option<RunKey>,
    rivalled: Option<RivalKey>,
}
