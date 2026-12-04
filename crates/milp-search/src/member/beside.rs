//! Side-by-side repair mends interleaved with core branch-and-bound slices while unheld.

use std::sync::Arc;

use milp_core::control::{tally, work};
use milp_core::invariant;
use milp_core::model::{level, problem};
use milp_core::space::shared::Shared as _;
use milp_core::space::{self, acceptor, hold};

use crate::heur::breakout::{self, frame};
use crate::heur::{candidate, evaluator, improvement};
use crate::member;
use crate::state;

/// Factory creating one level's [`Mend`] from the shared state when the side-by-side gate opens.
pub type Factory<'p, D> = Box<dyn FnMut(&state::MipState<D>) -> Option<Box<dyn Mend<D> + 'p>> + 'p>;

/// One level's incremental repair running alongside branch-and-bound while no incumbent exists.
pub trait Mend<D: state::Domain> {
    /// Advances the repair by one work `slice`, offering found points and returning work spent.
    fn advance(
        &mut self,
        state: &mut state::MipState<D>,
        slice: work::Units,
    ) -> Result<Turn, invariant::Error>;
}

/// Work spent by one slice of a [`Mend`] and whether it has remaining work at the level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Turn {
    /// Spent the given units and can advance again on a later slice.
    Going(work::Units),
    /// Spent the given units and finished for this level.
    Ended(work::Units),
}

/// Weighted-violation breakout repair implementing [`Mend`] beside the core branch-and-bound search.
pub struct Breakout<'p, A: acceptor::Acceptor> {
    build: member::Build<'p, A>,
    weights: work::Weights,
    running: Option<Running<A>>,
}

impl<'p, A> Breakout<'p, A>
where
    A: acceptor::Acceptor + hold::HoldLowering + space::Space + 'p,
{
    const ROUNDS: u64 = 8;
    const OFFSET: u64 = 1_000_000;

    /// Returns a [`Factory`] constructing a [`Breakout`] mend for each level.
    pub fn factory<D>(maker: member::Maker<'p, A>, weights: work::Weights) -> Factory<'p, D>
    where
        D: state::Domain<Witness = A::Witness> + 'p,
    {
        Box::new(move |_: &state::MipState<D>| {
            Some(Box::new(Breakout {
                build: maker(),
                weights,
                running: None,
            }) as Box<dyn Mend<D> + 'p>)
        })
    }

    fn offer<D>(
        state: &mut state::MipState<D>,
        mip: &problem::MipProblem,
        acceptor: &A,
        candidate: candidate::Candidate,
        meter: &mut work::Meter,
    ) where
        D: state::Domain<Witness = A::Witness>,
    {
        if let Ok(evaluated) =
            evaluator::Evaluator.evaluate(candidate, mip, &space::Identity, acceptor, None, meter)
            && let Some(solution) = evaluated.outward(acceptor)
        {
            milp_core::space::shared::Shared::offer(state, solution);
        }
    }

    fn begin<D>(&mut self, state: &mut state::MipState<D>) -> Result<Turn, invariant::Error>
    where
        D: state::Domain<Witness = A::Witness>,
    {
        let Some((mip, acceptor, read)) = (self.build)()? else {
            return Ok(Turn::Ended(work::Units::new(0)));
        };
        let level = state.level().id();
        let (caps, lowering) = member::Lowered::of(&mip, &acceptor, state, self.weights)?;
        let (rows, columns) = (caps.rows, caps.columns);
        let formed = self.weights.read(read).add(lowering);
        let openers = crate::heur::coverdrop::CoverDrop::openers(&mip, &columns);
        let entries = u64::try_from(
            mip.rows()
                .iter()
                .map(|(_, row)| row.terms().len())
                .sum::<usize>(),
        )
        .unwrap_or(u64::MAX);
        let mut meter = work::Meter::default();
        let layout = Arc::new(improvement::Layout::new(Arc::clone(&mip), &rows, &columns));
        let cap = entries
            .saturating_mul(Breakout::<A>::ROUNDS)
            .saturating_add(Breakout::<A>::OFFSET);
        let frame = Arc::new(frame::Frame::new(layout, openers));
        // With no row a cover can break and no held limit, a cover meets every row and the passes
        // after the members build such points: nothing to mend, so it ends with no offer.
        let mendable = frame.sided() || !rows.is_empty() || !columns.is_empty();
        let repair = mendable
            .then(|| breakout::Breakout::lowest(Arc::clone(&frame), level, cap))
            .flatten();
        let touched = repair
            .as_ref()
            .map_or(0, breakout::Breakout::touched)
            .saturating_add(frame.read());
        meter.charge(
            self.weights.polish(touched),
            tally::Tally::polished(touched),
        );
        match repair {
            Some(repair) => {
                milp_core::space::shared::Shared::count(
                    state,
                    meter.tally().add(tally::Tally::read(read)),
                );
                self.running = Some(Running {
                    mip,
                    acceptor,
                    repair,
                });
                Ok(Turn::Going(meter.spent().add(formed)))
            }
            None => Ok(Breakout::<A>::ended(state, &meter, formed, read)),
        }
    }

    fn ended<D>(
        state: &mut state::MipState<D>,
        meter: &work::Meter,
        formed: work::Units,
        read: u64,
    ) -> Turn
    where
        D: state::Domain<Witness = A::Witness>,
    {
        milp_core::space::shared::Shared::count(state, meter.tally().add(tally::Tally::read(read)));
        Turn::Ended(meter.spent().add(formed))
    }
}

impl<'p, A, D> Mend<D> for Breakout<'p, A>
where
    A: acceptor::Acceptor + hold::HoldLowering + space::Space + 'p,
    D: state::Domain<Witness = A::Witness>,
{
    fn advance(
        &mut self,
        state: &mut state::MipState<D>,
        slice: work::Units,
    ) -> Result<Turn, invariant::Error> {
        let Some(running) = self.running.as_mut() else {
            return self.begin(state);
        };
        let before = running.repair.touched();
        let bought = slice.get().saturating_mul(64) / u64::from(self.weights.polish_per_64.max(1));
        let ended = running.repair.advance(before.saturating_add(bought.max(1)));
        let touched = running.repair.touched().saturating_sub(before);
        let spent = self.weights.polish(touched);
        let mut meter = work::Meter::default();
        meter.charge(spent, tally::Tally::polished(touched));
        // A cover that met every row of a problem with no side row had nothing to mend.
        let weighed = running.repair.weighed() || running.repair.sided();
        let going = match ended {
            breakout::Ended::Paused => true,
            breakout::Ended::Found(_) | breakout::Ended::Built(_) if !weighed => false,
            breakout::Ended::Found(candidate) => {
                Breakout::offer(
                    state,
                    &running.mip,
                    &running.acceptor,
                    candidate,
                    &mut meter,
                );
                true
            }
            breakout::Ended::Built(candidate) => {
                Breakout::offer(
                    state,
                    &running.mip,
                    &running.acceptor,
                    candidate,
                    &mut meter,
                );
                false
            }
            breakout::Ended::Exhausted => false,
        };
        milp_core::space::shared::Shared::count(
            state,
            meter.tally().add(tally::Tally::action(meter.spent())),
        );

        Ok(match going {
            true => Turn::Going(meter.spent()),
            false => Turn::Ended(meter.spent()),
        })
    }
}

// Runs a caller's mend beside the core search on an unheld level while its work is at most half
// the core's work at that level.
pub(crate) struct Beside<'p, D: state::Domain> {
    factory: Option<Factory<'p, D>>,
    level: Option<level::Id>,
    mending: Mending<'p, D>,
    own: work::Units,
    core: work::Units,
}

impl<'p, D: state::Domain> Beside<'p, D> {
    pub(crate) fn new(factory: Option<Factory<'p, D>>) -> Beside<'p, D> {
        Beside {
            factory,
            level: None,
            mending: Mending::Untried,
            own: work::Units::new(0),
            core: work::Units::new(0),
        }
    }

    pub(crate) fn core(&mut self, spent: work::Units) {
        self.core = self.core.add(spent);
    }

    pub(crate) fn advance(
        &mut self,
        state: &mut state::MipState<D>,
        slice: work::Units,
    ) -> Result<Option<work::Units>, invariant::Error> {
        let level = milp_core::space::shared::Shared::level(state).id();
        if self.level != Some(level) {
            self.level = Some(level);
            self.mending = Mending::Untried;
            self.own = work::Units::new(0);
            self.core = work::Units::new(0);
        }
        let due = self.factory.is_some()
            && !matches!(self.mending, Mending::Ended)
            && milp_core::space::shared::Shared::value(state).is_none()
            && self.core.get() > 0
            && self.own.get().saturating_mul(2) <= self.core.get();
        if !due {
            return Ok(None);
        }
        if matches!(self.mending, Mending::Untried)
            && let Some(factory) = self.factory.as_mut()
        {
            self.mending = match factory(state) {
                Some(mend) => Mending::Running(mend),
                None => Mending::Ended,
            };
        }
        let Mending::Running(mend) = &mut self.mending else {
            return Ok(None);
        };

        let spent = match mend.advance(state, slice)? {
            Turn::Going(spent) => spent,
            Turn::Ended(spent) => {
                self.mending = Mending::Ended;
                spent
            }
        };
        self.own = self.own.add(spent);

        Ok(Some(spent))
    }
}

struct Running<A> {
    mip: Arc<problem::MipProblem>,
    acceptor: A,
    repair: breakout::Breakout,
}

enum Mending<'p, D: state::Domain> {
    Untried,
    Running(Box<dyn Mend<D> + 'p>),
    Ended,
}
