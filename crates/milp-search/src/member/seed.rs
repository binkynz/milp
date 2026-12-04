//! Rescue, rival, and pre-retry trial construction pass for a session case.

use std::time::Instant;

use milp_core::certificate::proof;
use milp_core::control::{net, tally, work};
use milp_core::invariant;
use milp_core::model::level;
use milp_core::space::shared::Shared as _;
use milp_core::space::{self, acceptor, hold, record, shared, solution};

use crate::member::{self, pass, polish};
use crate::portfolio::method;
use crate::state;

/// Post-member fix-and-propagate construction pass serving as pre-retry trial, rescue seed, and
/// incumbent rival at most once per `(level, holds)`.
pub struct Seed<'p, A: acceptor::Acceptor> {
    pass: pass::Pass<'p, A>,
    net: net::SafetyNet,
    rival: polish::Switch,
    ran: Option<HoldKey>,
    held: Vec<solution::Solution<A::Witness>>,
    kept: Vec<solution::Solution<A::Witness>>,
}

impl<'p, A: acceptor::Acceptor + hold::HoldLowering + space::Space> Seed<'p, A> {
    /// Creates a construction seed pass from `build`, `weights`, `grain`, and `net`.
    pub fn new(
        build: member::Build<'p, A>,
        weights: work::Weights,
        grain: work::Units,
        net: net::SafetyNet,
    ) -> Seed<'p, A> {
        Seed {
            pass: pass::Pass::new(build, weights, grain),
            net,
            rival: polish::Switch::On,
            ran: None,
            held: Vec::new(),
            kept: Vec::new(),
        }
    }

    /// Applies rival enablement and reading limits from polish `settings`.
    pub fn ruled(self, settings: &polish::Settings) -> Seed<'p, A> {
        Seed {
            pass: self.pass.ruled(settings.seed_readings),
            rival: settings.seed,
            ..self
        }
    }

    /// Runs the pre-retry construction trial on an unheld component against `bound`.
    ///
    /// Candidates meeting `bound` are offered immediately under [`member::ProbeOffer::Now`] or
    /// stored for [`Seed::release`] under [`member::ProbeOffer::Held`]; remaining candidates are
    /// kept for later rescue or rival evaluation.
    pub fn probe<D>(
        &mut self,
        state: &mut state::MipState<D>,
        left: work::Units,
        bound: Option<proof::Proven>,
        offer: member::ProbeOffer,
        then: Option<level::Id>,
    ) -> Result<(work::Units, member::Trial), invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        self.spanned(state, "probe", |seed, state| {
            if state.incumbent().is_some() || state.bound() == Some(proof::Proven::Infeasible) {
                return Ok((work::Units::new(0), member::Trial::Open));
            }
            let (spent, solutions) = seed.construct(state, None, |metered, formed| {
                tally::Tally::overran(metered.add(formed).less(left))
            })?;
            let closes =
                |state: &state::MipState<D>, solution: &solution::Solution<A::Witness>| match (
                    state.worth(solution.proof().witness()),
                    bound,
                ) {
                    (Some(value), Some(proof::Proven::Bound(bound))) => value <= bound,
                    _ => false,
                };
            let (closing, kept): (Vec<_>, Vec<_>) = solutions
                .into_iter()
                .partition(|solution| closes(state, solution));
            // Where it closes and a next level is named, re-run with ties ordered by that level
            // and keep the closing point that next level ranks best.
            let (spent, closing) = match then {
                Some(then) if !closing.is_empty() => {
                    let before = left.less(spent);
                    let (more, tied) =
                        seed.pass.run(state, Some(then), None, |metered, formed| {
                            tally::Tally::overran(metered.add(formed).less(before))
                        })?;
                    let points = closing
                        .into_iter()
                        .chain(tied.into_iter().filter(|solution| closes(state, solution)))
                        .collect();

                    (
                        spent.add(more),
                        member::Tied::new(then).choose(state.domain(), points),
                    )
                }
                _ => (spent, closing),
            };
            let trial = match closing.is_empty() {
                true => member::Trial::Open,
                false => member::Trial::Closing,
            };
            seed.kept = kept;
            match offer {
                member::ProbeOffer::Now => {
                    seed.held = Vec::new();
                    for solution in closing {
                        milp_core::space::shared::Shared::offer(state, solution);
                    }
                }
                member::ProbeOffer::Held => seed.held = closing,
            }

            Ok((spent, trial))
        })
    }

    /// Offers closing candidates held back by [`Seed::probe`] at zero work cost unless the
    /// incumbent already meets the bound.
    pub fn release<D>(&mut self, state: &mut state::MipState<D>) -> Result<(), invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let key = HoldKey {
            level: state.level().id(),
            held: state.held().to_vec(),
        };
        let held = std::mem::take(&mut self.held);
        let met = match (state.value(), state.bound()) {
            (_, Some(proof::Proven::Infeasible)) => true,
            (Some(value), Some(proof::Proven::Bound(bound))) => bound >= value,
            _ => false,
        };
        if held.is_empty() || self.ran.as_ref() != Some(&key) || met {
            return Ok(());
        }
        let (_, ()) = self.spanned(state, "release", |_, state| {
            state.advancing(method::Kind::Construction);
            for solution in held {
                milp_core::space::shared::Shared::offer(state, solution);
            }

            Ok((work::Units::new(0), ()))
        })?;

        Ok(())
    }

    /// Runs rescue construction when `state` has no incumbent, booking work beyond `left` as overrun.
    pub fn seed<D>(
        &mut self,
        state: &mut state::MipState<D>,
        left: work::Units,
    ) -> Result<work::Units, invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let (spent, ()) = self.spanned(state, "rescue", |seed, state| {
            if state.incumbent().is_some() {
                milp_core::space::record::Recorder::event(
                    state.domain_mut(),
                    record::Event::Gated(record::Constructed::Seed),
                );
                return Ok((work::Units::new(0), ()));
            }
            if state.bound() == Some(proof::Proven::Infeasible) {
                return Ok((work::Units::new(0), ()));
            }
            let (spent, solutions) = match seed.take(state) {
                Some(kept) => {
                    state.advancing(method::Kind::Construction);
                    (work::Units::new(0), kept)
                }
                None => seed.construct(state, None, |metered, formed| {
                    tally::Tally::overran(metered.add(formed).less(left))
                })?,
            };
            let points = u64::try_from(solutions.len()).unwrap_or(u64::MAX);
            let offered = solutions.into_iter().fold(None, |best, solution| {
                match milp_core::space::shared::Shared::offer(state, solution) {
                    shared::Offered::Improved => Some(shared::Offered::Improved),
                    shared::Offered::Kept => best.or(Some(shared::Offered::Kept)),
                }
            });
            milp_core::space::record::Recorder::event(
                state.domain_mut(),
                record::Event::Constructed {
                    by: record::Constructed::Seed,
                    offered,
                    points,
                    work: spent,
                },
            );

            Ok((spent, ()))
        })?;

        Ok(spent)
    }

    /// Runs rival construction against an open incumbent within optional `room`, returning work
    /// spent and unoffered candidate solutions for further polishing.
    pub fn improve<D>(
        &mut self,
        state: &mut state::MipState<D>,
        room: Option<work::Units>,
    ) -> Result<(work::Units, Vec<solution::Solution<A::Witness>>), invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let Some(value) = state.value() else {
            return Ok((work::Units::new(0), Vec::new()));
        };
        let met = match state.bound() {
            Some(proof::Proven::Bound(bound)) => bound >= value,
            Some(proof::Proven::Infeasible) => true,
            None => false,
        };
        if met {
            return Ok((work::Units::new(0), Vec::new()));
        }
        if self.net.fired() {
            self.release(state)?;

            return Ok((work::Units::new(0), Vec::new()));
        }
        // What the trial kept back is the rival, its work charged when it ran.
        if let Some(kept) = self.take(state) {
            return Ok((work::Units::new(0), kept));
        }
        let key = HoldKey {
            level: state.level().id(),
            held: state.held().to_vec(),
        };
        if self.ran.as_ref() == Some(&key) || self.rival == polish::Switch::Off {
            return Ok((work::Units::new(0), Vec::new()));
        }

        // Past the share to improve a solution already held, so kept as improvement, its
        // formation as setup, as the improvement keeps its own.
        self.spanned(state, "rival", |seed, state| {
            seed.construct(state, room, |metered, formed| {
                tally::Tally::improved(metered).add(tally::Tally::charged(formed))
            })
        })
    }

    fn take<D>(&mut self, state: &state::MipState<D>) -> Option<Vec<solution::Solution<A::Witness>>>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let key = HoldKey {
            level: state.level().id(),
            held: state.held().to_vec(),
        };
        let kept: Vec<_> = std::mem::take(&mut self.held)
            .into_iter()
            .chain(std::mem::take(&mut self.kept))
            .collect();

        (!kept.is_empty() && self.ran.as_ref() == Some(&key)).then_some(kept)
    }

    fn spanned<D, T>(
        &mut self,
        state: &mut state::MipState<D>,
        from: &'static str,
        pass: impl FnOnce(
            &mut Self,
            &mut state::MipState<D>,
        ) -> Result<(work::Units, T), invariant::Error>,
    ) -> Result<(work::Units, T), invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let started = Instant::now();
        let span = tracing::info_span!(
            "seed",
            work = tracing::field::Empty,
            pass = tracing::field::Empty,
            from = tracing::field::Empty,
            touched = tracing::field::Empty,
            kept = tracing::field::Empty,
        );
        let (spent, made) = span.in_scope(|| pass(self, state))?;
        span.record("work", spent.get());
        span.record("pass", "seed");
        span.record("from", from);
        state.charge(spent);
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(started.elapsed()),
        );

        Ok((spent, made))
    }

    fn construct<D>(
        &mut self,
        state: &mut state::MipState<D>,
        room: Option<work::Units>,
        past: impl FnOnce(work::Units, work::Units) -> tally::Tally,
    ) -> Result<(work::Units, Vec<solution::Solution<A::Witness>>), invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let key = HoldKey {
            level: state.level().id(),
            held: state.held().to_vec(),
        };
        if self.ran.as_ref() == Some(&key) {
            return Ok((work::Units::new(0), Vec::new()));
        }
        self.ran = Some(key);

        self.pass.run(state, None, room, past)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct HoldKey {
    level: level::Id,
    held: Vec<hold::Hold>,
}
