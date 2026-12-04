use std::rc::Rc;
use std::sync::Arc;

use milp_core::control::{net, work};
use milp_core::cut::families;
use milp_core::lp::{self, chunk, domain, formulation, vertex};
use milp_core::model::{level, problem};
use milp_search::ledger::kept;
use milp_search::member;
use milp_search::node::bound;
use milp_search::portfolio::method;
use milp_search::state;
use milp_search::tree::{self, constants, settings};
use milp_simplex::{outcome, solve};

use crate::{oracle, recorder};

// A hand-built program's node LP as the search forms it over the program itself, unreduced, so
// its columns are the program's own; the exact acceptor over its rows, which the search's parts
// read as their domain; and the program, which the state a part reports to ranks by.
pub struct Formed {
    pub problem: Arc<problem::MipProblem>,
    pub lp: lp::NodeLp,
    pub oracle: oracle::Oracle,
}

impl Formed {
    pub fn new(problem: problem::MipProblem) -> Formed {
        let problem = Arc::new(problem);

        Formed {
            lp: lp::NodeLp::new(formulation::Formulation::new(Arc::clone(&problem)).unwrap()),
            oracle: oracle::Oracle::new(
                Arc::clone(&problem),
                Rc::new(member::Holds::new(Arc::clone(&problem))),
            ),
            problem,
        }
    }

    // The first level's objective made the engine's.
    pub fn activate(&mut self) {
        let objective = self
            .lp
            .formulation()
            .objective(level::Id::new(0))
            .unwrap()
            .id();
        let (_, engine) = self.lp.parts();
        engine.activate(objective).unwrap();
    }

    // The first level's objective made the engine's and the root solved to its optimum: its point,
    // its boxes and its value.
    pub fn root(&mut self) -> (vertex::Vertex, domain::Domain, f64) {
        self.activate();
        let outcome::Outcome::Optimal(view) = Formed::solve(&mut self.lp) else {
            panic!("the root has no optimum");
        };
        let values = view.values().map(|(_, value)| value).collect();
        let value = view.objective();
        let domain = domain::Domain::read(
            self.lp.engine(),
            self.lp.formulation().map(),
            self.lp.trail().steering(),
        )
        .unwrap();

        (vertex::Vertex::new(values), domain, value)
    }

    // The engine's LP solved under a thousand pivots, its outcome as the engine gives it.
    pub fn solve(lp: &mut lp::NodeLp) -> outcome::Outcome<'_> {
        let (_, engine) = lp.parts();

        engine
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(1_000),
                },
                cutoff: None,
                bound: solve::Bound::Each,
            })
            .unwrap()
    }

    // The state the first level reports to, at its last level.
    pub fn state(&self) -> state::MipState<kept::Kept<recorder::Recorder>> {
        let first = level::Id::new(0);

        state::MipState::new(
            kept::Kept::new(recorder::Recorder::new(Arc::clone(&self.problem)), first),
            level::View::new(first, level::Position::Last),
            method::Kind::BranchAndBound,
        )
    }

    // A tree at the root as the LP stands, under the bound given, at the first and last level.
    pub fn tree(&self, bound: bound::Bound) -> tree::Tree {
        tree::Tree::new(tree::Init {
            level: level::Id::new(0),
            position: level::Position::Last,
            root: self.lp.mark(),
            bound,
            chunk: chunk::Chunk::new(&self.lp, work::Weights::default()),
            epoch: 0,
            separators: None,
            local: milp_core::cut::local::Local::default(),
        })
    }

    // The search's constants under these settings, with every standard family, the default
    // weights and the calibrated slice and grain.
    pub fn constants(settings: settings::Settings) -> constants::Constants {
        let calibrated = milp_search::settings::Settings::default();

        constants::Constants::new(
            families::Families::of(families::Mode::On),
            milp_core::cut::gomory::settings::Settings::default(),
            milp_core::cut::settings::Settings::default(),
            settings,
            work::Weights::default(),
            work::Grain::new(calibrated.slice, calibrated.grain),
            net::SafetyNet::Off,
        )
    }
}
