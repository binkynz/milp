//! An exact acceptor over a covering program's own rows, because a prefix check compares the points members find and must refuse every point the rows refuse, at any size.

use std::rc::Rc;
use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::cut::base;
use milp_core::invariant;
use milp_core::model::{column, level, problem, row};
use milp_core::space::{self, acceptor, hold, point, solution};
use milp_core::testing::lexicographic;
use milp_search::member;

// A point is an answer when it lies in every box and meets every row exactly, ranked by its value
// at every level and then its tie amounts. What holding a level does to its boxes is the one
// reading of the rows the pipeline shares with every domain over the program. Each check reports
// the entries it read as the count given, none by default.
#[derive(Clone, Debug)]
pub struct Oracle {
    problem: Arc<problem::MipProblem>,
    holds: Rc<member::Holds>,
    reported: u64,
}

impl Oracle {
    pub fn new(problem: Arc<problem::MipProblem>, holds: Rc<member::Holds>) -> Oracle {
        Oracle {
            problem,
            holds,
            reported: 0,
        }
    }

    // The same acceptor, each check reporting that it read `entries`.
    pub fn reporting(self, entries: u64) -> Oracle {
        Oracle {
            reported: entries,
            ..self
        }
    }

    // The point's key at a level: its value there, and at the last level its tie amounts. The
    // levels before are held, so they take no part in it.
    pub fn ranked(
        problem: &problem::MipProblem,
        point: &point::Point,
        level: usize,
    ) -> solution::Rank {
        let exact = lexicographic::Lexicographic::new(problem);
        let values = exact.values(point);
        let last = values.len().saturating_sub(1);

        solution::Rank::new(
            vec![values.get(level.min(last)).copied().unwrap_or(i128::MAX)],
            match level >= last {
                true => exact.amounts(point, exact.width()),
                false => Vec::new(),
            },
        )
    }
}

impl acceptor::Acceptor for Oracle {
    type Witness = point::Point;

    fn accept(
        &self,
        point: &point::Point,
        meter: &mut work::Meter,
    ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
        meter.report(self.reported);
        match lexicographic::Lexicographic::new(&self.problem).meets(point) {
            true => Ok(proof::Accepted::new(point.clone(), self.rank(point))),
            false => Err(acceptor::Refusal::new()),
        }
    }

    // Its value at every level, then its tie amounts.
    fn rank(&self, witness: &point::Point) -> solution::Rank {
        let exact = lexicographic::Lexicographic::new(&self.problem);

        solution::Rank::new(exact.values(witness), exact.amounts(witness, exact.width()))
    }
}

impl hold::HoldLowering for Oracle {
    fn hold(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.holds.hold(level, value)
    }

    fn cap(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.holds.cap(level, value)
    }

    fn support(&self, level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        self.holds.support(level)
    }
}

impl base::BaseSource for Oracle {}

// The program is the caller's own, so every fixing and point is in its columns as given.
impl space::Space for Oracle {}
