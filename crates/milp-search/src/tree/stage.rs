//! Build the search engine in three incremental pieces on the first level that runs, because components closed by other methods should not pay to build an unused engine.

use std::sync::Arc;

use milp_core::control::{job, tally, work};
use milp_core::cut::pool;
use milp_core::invariant;
use milp_core::lp::structure::store;
use milp_core::lp::{self, formulation};
use milp_core::model::problem;
use milp_core::space::{method, start};

use crate::tree::settings;

// The search's engine, built on the first level the search runs, so a component another method
// closes never pays for its problem. A row nothing can meet leaves no engine: there is no point.
// Building it takes three pieces, built one at a time so the job's check runs between them:
// forming the caller's problem, its formulation with the engine model, and the engine, loaded
// with the basis the caller gave, if it gave one. They are priced as the
// pieces of one setup, by the formulation's nonzeros, the nonzeros the caller removed before
// handing the problem on (so a reduced problem's setup costs what the problem it came from would
// have, and the members after the search keep their share of the level) and the entries the
// caller read to form the problem, counted as setup with all of them read, so whether they run in
// one call or several they are charged what the setup taken whole is charged.
#[derive(Debug)]
pub(crate) enum Stage<F, A> {
    Pending(F),
    Building(Box<Building<A>>),
    Ready(Box<Ready<A>>),
    Unreachable,
}

impl<F, A> Stage<F, A>
where
    F: FnMut() -> Result<method::Formed<A>, invariant::Error>,
{
    // Builds the next piece and returns what it cost; none when nothing is left to build, or when
    // the job's check inside the formulation's build stopped it, which leaves the stage as it was.
    // The engine pivots by the dual rules `settings` gives an LP of its rows. Under a lent job the
    // formulation reads its rows with the job's check every `grain`.
    pub(crate) fn piece(
        &mut self,
        weights: work::Weights,
        settings: &settings::Settings,
        (job, grain): (Option<&job::Job>, work::Grain),
    ) -> Result<Option<tally::Tally>, invariant::Error> {
        if let Stage::Pending(form) = self {
            let formed = match form()? {
                method::Formed::Ready(problem, domain, read) => Some((problem, domain, read, None)),
                method::Formed::Started(problem, domain, read, start) => {
                    Some((problem, domain, read, Some(start)))
                }
                method::Formed::Unreachable => None,
                // The job stopped while the problem was formed: the stage stays pending, which
                // proves nothing.
                method::Formed::Stopped => return Ok(None),
            };
            let (stage, piece) = match formed {
                Some((problem, domain, read, start)) => {
                    let (pricer, removal) = work::Cumulative::removed(weights, read.removed);
                    let (pricer, piece) = pricer.take(weights, 0, read.entries);
                    let piece = removal.add(piece);
                    let building = Building::Formed {
                        problem,
                        domain,
                        pricer,
                        start,
                    };
                    (Stage::Building(Box::new(building)), piece)
                }
                None => (Stage::Unreachable, tally::Tally::default()),
            };
            *self = stage;
            return Ok(Some(piece));
        }
        if !matches!(self, Stage::Building(_)) {
            return Ok(None);
        }
        let Stage::Building(building) = std::mem::replace(self, Stage::Unreachable) else {
            return Err(invariant::Error::new(&"search::stage::piece"));
        };

        let (stage, piece) = match *building {
            Building::Formed {
                problem,
                domain,
                pricer,
                start,
            } => match Stage::<F, A>::formulation(
                Arc::clone(&problem),
                job.map(|job| formulation::Paced::new(job, weights.line_scan_per_64, grain))
                    .as_mut(),
            ) {
                Ok(formulation) => {
                    let (pricer, piece) = pricer.take(weights, formulation.nonzeros(), 0);
                    let building = Building::Formulated {
                        formulation: Box::new(formulation),
                        domain,
                        pricer,
                        start,
                    };
                    (Stage::Building(Box::new(building)), piece)
                }
                Err(problem::Error::Unreachable) => (Stage::Unreachable, tally::Tally::default()),
                // Stopped part way: the partial build is dropped, and the problem waits formed.
                Err(problem::Error::Stopped) => {
                    *self = Stage::Building(Box::new(Building::Formed {
                        problem,
                        domain,
                        pricer,
                        start,
                    }));
                    return Ok(None);
                }
                Err(_) => return Err(invariant::Error::new(&"search::stage::ready")),
            },
            Building::Formulated {
                formulation,
                domain,
                pricer,
                start,
            } => {
                let (_, piece) = pricer.take(weights, 0, 0);
                let rules = settings.rules(formulation.engine().rows());
                let mut lp = lp::NodeLp::ruled(*formulation, rules);
                // A given basis is only where the first solve starts; its refactorisation is
                // charged to that solve, as any load's is.
                if let Some(start) = start {
                    lp.start(&start).map_err(|error| {
                        invariant::Error::engine(&"search::stage::start", &error)
                    })?;
                }
                (Stage::Ready(Box::new(Ready::new(lp, domain))), piece)
            }
        };
        *self = stage;
        Ok(Some(piece))
    }
}

impl<F, A> Stage<F, A> {
    // Whether some pieces are built and the engine is not: the job stopped between them.
    pub(crate) fn building(&self) -> bool {
        matches!(self, Stage::Building(_))
    }

    // Whether nothing is built yet: forming the problem was stopped.
    pub(crate) fn pending(&self) -> bool {
        matches!(self, Stage::Pending(_))
    }

    pub(crate) fn get(&mut self) -> Option<&mut Ready<A>> {
        match self {
            Stage::Ready(ready) => Some(ready),
            Stage::Pending(_) | Stage::Building(_) | Stage::Unreachable => None,
        }
    }

    pub(crate) fn node(&self) -> Option<&lp::NodeLp> {
        match self {
            Stage::Ready(ready) => Some(ready.node()),
            Stage::Pending(_) | Stage::Building(_) | Stage::Unreachable => None,
        }
    }

    pub(crate) fn domain(&self) -> Option<&A> {
        match self {
            Stage::Ready(ready) => Some(ready.domain()),
            Stage::Pending(_) | Stage::Building(_) | Stage::Unreachable => None,
        }
    }

    // The formulation with every row an indicator record names held out of the engine from its
    // build on: the record's columns steer branching without the row, so the LP need not carry
    // it until a point breaks it, and with it out the LP is the one the rule's other rows give.
    // Its sides are read as the problem gives them, a free side free: every reader of the node LP
    // here tells a free side from a bound, and a boxed problem builds as `holding` would.
    fn formulation(
        problem: Arc<problem::MipProblem>,
        paced: Option<&mut formulation::Paced<'_>>,
    ) -> Result<formulation::Formulation, problem::Error> {
        let named: Vec<milp_core::model::row::Id> = problem
            .indicators()
            .records()
            .iter()
            .map(|record| record.row())
            .collect();

        formulation::Formulation::holding_sided(problem, &named, paced)
    }
}

// The search's setup part way, with what its pieces were charged so far: the caller's problem
// formed, then its formulation with the engine model built from it, each with the basis the
// caller gave its LP to start from, if any. The engine itself is the last piece.
#[derive(Debug)]
pub(crate) enum Building<A> {
    Formed {
        problem: Arc<problem::MipProblem>,
        domain: A,
        pricer: work::Cumulative,
        start: Option<start::Start>,
    },
    Formulated {
        formulation: Box<formulation::Formulation>,
        domain: A,
        pricer: work::Cumulative,
        start: Option<start::Start>,
    },
}

// The search's node LP, the cut pool that keeps what the root loops selected across levels, the
// running level's store of cliques and implications, empty unless a propagator reads it, and what
// the search reads of the problem's domain.
#[derive(Debug)]
pub(crate) struct Ready<A> {
    lp: lp::NodeLp,
    pool: pool::CutPool,
    store: store::Store,
    domain: A,
}

impl<A> Ready<A> {
    pub(crate) fn new(lp: lp::NodeLp, domain: A) -> Ready<A> {
        Ready {
            lp,
            pool: pool::CutPool::new(),
            store: store::Store::default(),
            domain,
        }
    }

    pub(crate) fn lp(&mut self) -> &mut lp::NodeLp {
        &mut self.lp
    }

    pub(crate) fn node(&self) -> &lp::NodeLp {
        &self.lp
    }

    pub(crate) fn domain(&self) -> &A {
        &self.domain
    }

    pub(crate) fn parts(&mut self) -> (&mut lp::NodeLp, &mut pool::CutPool, &mut store::Store, &A) {
        (&mut self.lp, &mut self.pool, &mut self.store, &self.domain)
    }
}
