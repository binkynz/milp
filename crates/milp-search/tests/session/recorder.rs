use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::model::{level, problem, value};
use milp_core::space::{change, point, solution};
use milp_search::ledger;
use milp_search::lex::levels;
use milp_search::portfolio::method;

use crate::{event, oracle};

// The caller's side of a component's shared state: a point ranks at a level by its value there
// and, at the last, its tie amounts, and every point it ranks must meet its program's boxes and
// rows. It keeps what the state took in, in order, where the test reads it after the run.
#[derive(Clone, Debug)]
pub struct Recorder {
    problem: Arc<problem::MipProblem>,
    events: Rc<RefCell<Vec<event::Event>>>,
}

impl Recorder {
    pub fn new(problem: Arc<problem::MipProblem>) -> Recorder {
        Recorder {
            problem,
            events: Rc::new(RefCell::new(Vec::new())),
        }
    }

    pub fn events(&self) -> Vec<event::Event> {
        self.events.borrow().clone()
    }

    fn keep(&self, event: event::Event) {
        self.events.borrow_mut().push(event);
    }
}

impl ledger::Hook for Recorder {
    type Witness = point::Point;
    type Rank = solution::Rank;

    fn rank(&self, witness: &point::Point, level: level::Id) -> Option<solution::Rank> {
        assert!(
            milp_core::testing::lexicographic::Lexicographic::new(&self.problem).meets(witness),
            "{witness:?} breaks a box or a row"
        );

        Some(oracle::Oracle::ranked(&self.problem, witness, level.slot()))
    }

    fn value(&self, rank: &solution::Rank) -> value::Value {
        rank.value().unwrap_or(value::Value::from(i128::MAX))
    }

    fn participation(&self, _witness: &point::Point) -> levels::Participation {
        levels::Participation::Taking
    }

    fn found(&mut self, by: method::Kind, level: level::Id, value: value::Value) {
        let whole = value.integral().unwrap();
        self.keep(match by {
            method::Kind::Construction => event::Event::Seeded(level.slot(), whole),
            method::Kind::Improvement => event::Event::Polished(level.slot(), whole),
            method::Kind::BranchAndBound | method::Kind::Blocks | method::Kind::FirstPoint => {
                event::Event::Incumbent(level.slot(), whole)
            }
        });
    }

    fn proved(&mut self, level: level::Id, bound: proof::Proven) {
        self.keep(event::Event::Bound(level.slot(), bound));
    }

    fn fixed(&mut self, level: level::Id, change: change::Change) {
        self.keep(event::Event::Fixing(level.slot(), change));
    }

    fn solved_root(&mut self, level: level::Id) {
        self.keep(event::Event::Root(level.slot()));
    }
}
