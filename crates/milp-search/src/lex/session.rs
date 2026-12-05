//! Lexicographic multi-level session runner over components.

use std::fmt;

use milp_core::certificate::proof;
use milp_core::control::schedule as core_schedule;
use milp_core::control::{self, job, net, work};
use milp_core::invariant;
use milp_core::model::level;
use milp_core::space::{self, acceptor, hold};

use crate::ledger;
use crate::lex::{self, component, levels, pass, record, watch};
use crate::portfolio::{self, schedule};
use crate::{member, state};

/// Deterministic budget and schedule parameters for a [`Session`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SessionConfig {
    /// Whole job budget against which the past-work allowance is sized.
    pub budget: work::Units,
    /// Remaining budget after pre-session entry work.
    pub remaining: work::Units,
    /// Work slice handed to portfolio members per turn.
    pub slice: work::Units,
    /// Level-splitting, retry, and past-work schedule settings.
    pub schedule: core_schedule::Settings,
    /// Optional tie-search work allowance at the final level (`None` for exhaustive ties).
    pub ties: Option<work::Units>,
}

/// Runs a sequence of lexicographic levels over components under deterministic budget shares.
///
/// Each level receives a deterministic share of remaining work; within each pass, components run
/// lightest-first so overruns fall on larger shares. Finished levels hold each component at its
/// own limit (or the combined limit on multi-component `Max` levels) before advancing.
pub struct Session<'a, L> {
    spec: SessionSpec<'a, L>,
    config: SessionConfig,
    runtime: SessionRuntime<'a>,
}

impl<'a, L: fmt::Debug> Session<'a, L> {
    /// Creates a lexicographic session from its hold-rule plan, planned levels, budget config,
    /// safety net, and job handle.
    pub fn new(
        plan: &'a dyn lex::Plan<L>,
        levels: &'a [lex::LevelPlan<L>],
        config: SessionConfig,
        net: net::SafetyNet,
        job: &'a job::Job,
    ) -> Session<'a, L> {
        Session {
            spec: SessionSpec { plan, levels },
            config,
            runtime: SessionRuntime { net, job },
        }
    }

    /// Executes all planned levels across `components`, notifying `watch` at level and slice points.
    pub fn run<'p, A, D, W>(
        &self,
        components: &mut [component::Component<'p, A, D>],
        mut watch: Option<&mut W>,
    ) -> Result<lex::End, invariant::Error>
    where
        A: acceptor::Acceptor + hold::HoldLowering + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
        W: watch::Watch<component::Component<'p, A, D>> + lex::Observer<D>,
    {
        let mut remaining = self.config.remaining;
        let has_post_polish = components.len() == 1
            && components.first().is_some_and(|component| {
                let case = component.case();
                case.has_post_polish() && case.shared().domain().collected().is_none()
            });
        let bounded = self.config.schedule.past.allowance(self.config.budget);
        // Reserve a 20% tail slice of the bounded past-work allowance (capped at 20% of budget)
        // for post-schedule polish when seated on a single uncertified case so earlier levels'
        // run-on cannot starve it while leaving 80% of small shares for earlier levels.
        let post_reserve = match (has_post_polish, bounded) {
            (true, Some(total)) => total.portion(1, 5).min(self.config.budget.portion(1, 5)),
            (false, _) | (true, None) => work::Units::new(0),
        };
        let level_bounded = bounded.map(|total| total.less(post_reserve));
        let mut drawn = work::Units::new(0);
        let mut records: Vec<record::Record> = Vec::new();
        let mut ending = portfolio::Ended::Budget;
        for (index, level) in self.spec.levels.iter().enumerate() {
            if index > 0 && self.halted() {
                let stop_ended = self
                    .runtime
                    .job
                    .stopped()
                    .map_or(portfolio::Ended::Clock, portfolio::Ended::of);
                records.extend((index..self.spec.levels.len()).map(record::Record::unread));

                return Ok(lex::End::Stopped {
                    records,
                    at: index,
                    ended: ending.or(stop_ended),
                });
            }
            let left_levels = self.spec.levels.len().saturating_sub(index).max(1);
            let (share, slice) = match self.halted() {
                true => (work::Units::new(0), work::Units::new(0)),
                false => (
                    self.config
                        .schedule
                        .levels
                        .share(remaining, u64::try_from(left_levels).unwrap_or(1)),
                    self.config.slice,
                ),
            };
            let fired = self.runtime.net.fired();
            let span = tracing::info_span!(
                "level",
                point = control::Point::Level.name(),
                step = ?level.label,
                share = share.get(),
                work = tracing::field::Empty,
            );
            let _entered = span.enter();
            if let Some(watch) = watch.as_deref_mut() {
                watch::Watch::start(watch, index, components);
            }
            let allowance =
                lex::Allowance::new(self.config.ties).at(level, self.spec.plan, &records)?;
            let weighted = schedule::Weighted::new(slice, self.config.schedule);
            let pass = pass::Pass::new(self.runtime.net);
            let first = pass.advance(
                components,
                pass::Advance {
                    level,
                    schedule: weighted,
                    share,
                    allowance,
                    allowed: level_bounded.map(|bounded| bounded.less(drawn)),
                    entry: lex::Entry::Fresh,
                },
                watch.as_deref_mut(),
            )?;
            let mut spent = first.spent;
            let mut apart = first.apart;
            let mut past = first.past;
            let mut ran = first.ended;
            let mut starved = first.starved;

            let kept = self.config.schedule.levels.room(remaining, share);
            let infeasible = |components: &[component::Component<'p, A, D>]| {
                components
                    .iter()
                    .any(|component| component.bound() == Some(proof::Proven::Infeasible))
            };
            let without = |components: &[component::Component<'p, A, D>]| {
                components
                    .iter()
                    .any(|component| component.incumbent().is_none())
            };
            let mut seeded = work::Units::new(0);
            let mut stopped = lex::Stopped::Spent;
            let mut holding = false;
            for (round, room) in [kept, remaining].into_iter().enumerate() {
                if round > 0
                    && ((room <= kept && stopped == lex::Stopped::Spent) || !without(components))
                {
                    break;
                }
                let parts = match round {
                    0 => self.config.schedule.again,
                    _ => core_schedule::Again::Whole,
                };
                let runs = |components: &[component::Component<'p, A, D>],
                            room: work::Units,
                            spent: work::Units,
                            seeded: work::Units,
                            apart: work::Units,
                            starved: lex::Starved| {
                    !self.halted()
                        && !infeasible(components)
                        && starved == lex::Starved::Short
                        && without(components)
                        && room.less(spent.less(seeded).less(apart)).get() > 0
                        && spent.get() > 0
                };
                let earlier = level.position == level::Position::Earlier;
                let mut room = room;
                if parts.closing()
                    && (!parts.last_only() || !earlier)
                    && runs(components, room, spent, seeded, apart, starved)
                {
                    let offer = match (parts.kept(), earlier) {
                        (Some(_), true) => member::ProbeOffer::Held,
                        _ => member::ProbeOffer::Now,
                    };
                    holding = holding || offer == member::ProbeOffer::Held;
                    let then = match parts.tied() && earlier {
                        true => self
                            .spec
                            .levels
                            .get(index.saturating_add(1))
                            .map(|next| next.level),
                        false => None,
                    };
                    let mut trials = Vec::new();
                    for (at, component) in components.iter_mut().enumerate() {
                        if component.incumbent().is_some()
                            || component.bound() == Some(proof::Proven::Infeasible)
                        {
                            continue;
                        }
                        let (probe, trial) =
                            component.probe(self.within(remaining.less(spent)), offer, then)?;
                        spent = spent.add(probe);
                        seeded = seeded.add(probe);
                        trials.push((at, trial));
                    }
                    if let (Some(part), member::ProbeOffer::Held) = (parts.kept(), offer) {
                        let closing = |trial: &member::Trial| *trial == member::Trial::Closing;
                        match trials.iter().all(|(_, trial)| closing(trial)) {
                            true if !trials.is_empty() => {
                                room = room.min(spent.less(seeded).less(apart).add(share.portion(
                                    u64::from(part.numerator()),
                                    u64::from(part.denominator().get()),
                                )));
                            }
                            _ => {
                                for (at, _) in trials.iter().filter(|(_, trial)| closing(trial)) {
                                    if let Some(component) = components.get_mut(*at) {
                                        component.release()?;
                                    }
                                }
                            }
                        }
                    }
                }
                while runs(components, room, spent, seeded, apart, starved) {
                    let read: Option<Vec<_>> = parts.moving().then(|| {
                        components
                            .iter()
                            .map(component::Component::reading)
                            .collect()
                    });
                    let retry = pass.advance(
                        components,
                        pass::Advance {
                            level,
                            schedule: weighted,
                            share: parts.budget(room.less(spent.less(seeded).less(apart)), share),
                            allowance,
                            allowed: level_bounded.map(|bounded| bounded.less(drawn).less(past)),
                            entry: lex::Entry::Again,
                        },
                        watch.as_deref_mut(),
                    )?;
                    past = past.add(retry.past);
                    if retry.spent.get() == 0 {
                        break;
                    }
                    spent = spent.add(retry.spent);
                    apart = apart.add(retry.apart);
                    ran = ran.or(retry.ended);
                    starved = retry.starved;
                    if read.is_some_and(|read| {
                        components
                            .iter()
                            .map(component::Component::reading)
                            .eq(read)
                    }) {
                        stopped = lex::Stopped::Idle;
                        break;
                    }
                }
                if holding && !infeasible(components) {
                    for component in components
                        .iter_mut()
                        .filter(|component| component.incumbent().is_none())
                    {
                        component.release()?;
                    }
                }
                if !self.halted() && !infeasible(components) {
                    for component in components
                        .iter_mut()
                        .filter(|component| component.incumbent().is_none())
                    {
                        let seed = component.seed(self.within(remaining.less(spent)))?;
                        spent = spent.add(seed);
                        seeded = seeded.add(seed);
                        self.check();
                    }
                }
            }
            let mut polished = past;
            drawn = drawn.add(past);
            if !self.halted() && !infeasible(components) {
                for component in components.iter_mut() {
                    let beyond = self.within(
                        level_bounded
                            .map_or(work::Units::new(u64::MAX), |bounded| bounded.less(drawn)),
                    );
                    let made = component.polish(self.within(remaining.less(spent)), beyond)?;
                    spent = spent.add(made.within());
                    polished = polished.add(made.past());
                    drawn = drawn.add(made.drawn());
                    self.check();
                }
            } else if holding && !infeasible(components) {
                for component in components.iter_mut() {
                    component.release()?;
                }
            }
            if let Some(watch) = watch.as_deref_mut() {
                watch::Watch::end(watch, components);
            }
            remaining = remaining.less(spent);
            span.record("work", spent.add(polished).get());
            let clock_fired = fired || ran == portfolio::Ended::Clock || self.runtime.net.fired();
            ending = match clock_fired {
                true => ending.or(portfolio::Ended::Clock),
                false => ending.or(ran),
            };

            if infeasible(components) {
                return Ok(lex::End::Infeasible { records });
            }
            let all_proven = components.iter().all(|component| {
                matches!(
                    component.reading().closed(),
                    state::Closure::Closed | state::Closure::Tied
                )
            });
            // Stopped by the job's limit/memory/abort, or halted by the clock safety net before
            // proving this level: this level and every later one are recorded open, and no later
            // level starts.
            let halted_here = if let Some(cause) = self.runtime.job.stopped() {
                Some(portfolio::Ended::of(cause))
            } else if ending.stopped()
                && (ending != portfolio::Ended::Clock
                    || fired
                    || ran == portfolio::Ended::Clock
                    || !all_proven)
            {
                Some(ending)
            } else {
                None
            };
            if let Some(cause) = halted_here {
                records.push(record::Record::open(index, level, components));
                records.extend(
                    (index.saturating_add(1)..self.spec.levels.len()).map(record::Record::unread),
                );

                return Ok(lex::End::Stopped {
                    records,
                    at: index,
                    ended: ending.or(cause),
                });
            }
            records.push(record::Record::read(index, level, components));
            if components
                .iter()
                .any(|component| component.incumbent().is_none())
            {
                return Ok(lex::End::Unsolved {
                    records,
                    ended: ending,
                });
            }

            let holding = tracing::info_span!(
                "hold",
                point = control::Point::Level.name(),
                limits = tracing::field::Empty,
            );
            let _held = holding.enter();
            let limits = levels::Levels::hold(index, level, self.spec.plan, components)?;
            if !holding.is_disabled() {
                holding.record("limits", tracing::field::debug(&limits));
            }
            for (component, limit) in components.iter_mut().zip(limits) {
                component.hold(limit, level.level);
            }
        }

        // Single-component post-schedule polish over the unproved suffix `first_open..L`,
        // using the reserved 20% tail of `schedule.past` (or unscaled structural caps when unbounded).
        if has_post_polish
            && let Some(component) = components.first_mut()
            && !self.halted()
            && let Some(first_open) = records
                .iter()
                .position(|rec| rec.status() != record::Status::Proven)
        {
            let case = component.case_mut();
            let allowance = self.within(match bounded {
                Some(total) => total.less(drawn).min(self.config.budget.portion(1, 5)),
                None => work::Units::new(u64::MAX),
            });
            if allowance.get() > 0 {
                let open_rules: Vec<(level::Id, level::Rule)> =
                    (first_open..self.spec.levels.len())
                        .map(|i| {
                            let lp =
                                self.spec.levels.get(i).ok_or_else(|| {
                                    invariant::Error::new(&"session::post_polish")
                                })?;
                            Ok((lp.level, self.spec.plan.rule(i)?))
                        })
                        .collect::<Result<_, invariant::Error>>()?;
                let updated = case.post_polish(first_open, &open_rules, allowance)?;
                self.check();
                if let Some(updated) = updated {
                    if let (Some(rec), Some(&val)) = (records.get_mut(first_open), updated.first())
                    {
                        *rec = rec.replace_open(val);
                    }
                    for (offset, &val) in updated.iter().enumerate().skip(1) {
                        if let Some(rec) = records.get_mut(first_open.saturating_add(offset)) {
                            *rec = rec.invalidate(val);
                        }
                    }
                }
            }
        }

        Ok(lex::End::Solved {
            records,
            ended: ending,
        })
    }

    fn halted(&self) -> bool {
        self.runtime.net.fired() || self.runtime.job.stopped().is_some()
    }

    fn check(&self) {
        let _ = self.runtime.job.at(control::Point::Polish);
    }

    // Returns `room` unchanged: remaining-budget clamping would break strict prefix determinism;
    // each pass checks `job.at` / `pace.did` and halts cleanly on terminal `Cause::Limit`.
    fn within(&self, room: work::Units) -> work::Units {
        room
    }
}

struct SessionSpec<'a, L> {
    plan: &'a dyn lex::Plan<L>,
    levels: &'a [lex::LevelPlan<L>],
}

struct SessionRuntime<'a> {
    net: net::SafetyNet,
    job: &'a job::Job,
}
