//! Shared fix-and-propagate construction pass used by rescue, rival, and trial callers.

use milp_core::control::{tally, work};
use milp_core::invariant;
use milp_core::model::level;
use milp_core::space::shared::Shared as _;
use milp_core::space::{self, acceptor, hold, solution};

use crate::heur::{self, construction, evaluator};
use crate::member::{self, polish};
use crate::portfolio::method;
use crate::state;

/// Size-capped fix-and-propagate construction pass over a case's formed problem.
pub struct Pass<'p, A: acceptor::Acceptor> {
    build: member::Build<'p, A>,
    weights: work::Weights,
    grain: work::Units,
    readings: u64,
}

impl<'p, A: acceptor::Acceptor + hold::HoldLowering + space::Space> Pass<'p, A> {
    // Whole-grain floor and ceiling bounding construction effort independent of budget.
    const LEAST: u64 = 16;
    const MOST: u64 = 128;

    /// Creates a construction pass using `build`, `weights`, `grain`, and default reading limit.
    pub fn new(
        build: member::Build<'p, A>,
        weights: work::Weights,
        grain: work::Units,
    ) -> Pass<'p, A> {
        Pass {
            build,
            weights,
            grain,
            readings: polish::Settings::default().seed_readings,
        }
    }

    /// Returns this pass configured with an explicit `readings` cap in multiples of problem nonzeros.
    pub fn ruled(self, readings: u64) -> Pass<'p, A> {
        Pass { readings, ..self }
    }

    /// Runs construction at `state`'s active level (optionally breaking ties by `then` and capped
    /// by `room`), returning total work spent and evaluator-accepted solutions.
    pub fn run<D>(
        &mut self,
        state: &mut state::MipState<D>,
        then: Option<level::Id>,
        room: Option<work::Units>,
        past: impl FnOnce(work::Units, work::Units) -> tally::Tally,
    ) -> Result<(work::Units, Vec<solution::Solution<A::Witness>>), invariant::Error>
    where
        D: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let grain = self.grain.get().max(1);
        if room.is_some_and(|room| room.get() / grain < Self::LEAST) {
            return Ok((work::Units::new(0), Vec::new()));
        }
        state.advancing(method::Kind::Construction);
        let Some((mip, acceptor, read)) = (self.build)()? else {
            return Ok((work::Units::new(0), Vec::new()));
        };
        let (caps, lowering) = member::Lowered::of(&mip, &acceptor, state, self.weights)?;
        let (rows, columns) = (caps.rows, caps.columns);
        let nonzeros: usize = mip.rows().iter().map(|(_, row)| row.terms().len()).sum();
        let readings = self.weights.polish(
            u64::try_from(nonzeros)
                .unwrap_or(u64::MAX)
                .saturating_mul(self.readings),
        );
        let grains = readings
            .get()
            .div_ceil(grain)
            .clamp(Self::LEAST, Self::MOST);
        let formed = self.weights.read(read).add(lowering);
        let held = room.map(|room| room.less(formed).get() / grain);
        let grains = held.map_or(grains, |held| grains.min(held));
        let cap = work::Units::new(self.grain.get().saturating_mul(grains));
        let mut meter = work::Meter::default();
        if grains < Self::LEAST {
            milp_core::space::shared::Shared::count(
                state,
                past(work::Units::new(0), formed).add(tally::Tally::read(read)),
            );

            return Ok((formed, Vec::new()));
        }
        let construction = construction::Construction::new(&mip, state.level().id(), rows, columns);
        let construction = match then {
            Some(then) => construction.then(then),
            None => construction,
        };
        let built = construction.run(self.weights, cap, &mut meter);
        let solutions = match built {
            heur::Step::Done(candidates) => candidates
                .into_iter()
                .filter_map(|candidate| {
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
                })
                .collect(),
            heur::Step::Yield | heur::Step::Failed(_) => Vec::new(),
        };
        let span = tracing::Span::current();
        span.record("touched", meter.tally().polished_entries());
        span.record("kept", !solutions.is_empty());
        let spent = meter.spent().add(formed);
        milp_core::space::shared::Shared::count(
            state,
            meter
                .tally()
                .add(past(meter.spent(), formed))
                .add(tally::Tally::read(read)),
        );

        Ok((spent, solutions))
    }
}
