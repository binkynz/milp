use milp_core::certificate::proof;
use milp_core::control::{tally, work};
use milp_core::invariant;
use milp_core::model::{column, level, row, value};
use milp_core::space::{self, acceptor, change, hold, point, record, solution};
use milp_search::portfolio::method;
use milp_search::state;

use super::instance;

// Accepts a point that meets the instance's indicator records, the evaluator having checked its
// rows and boxes, and ranks it by its value at the level the state stands at and its tie
// amounts. Holds nothing beyond the level rows. As the state's domain it checks every point it
// ranks against every box, row and record, and keeps the incumbents and bounds it is told of.
#[derive(Clone, Debug)]
pub struct Oracle {
    pub instance: instance::Instance,
    pub level: usize,
    pub found: Vec<(method::Kind, i128)>,
    pub proved: Vec<proof::Proven>,
    pub counters: record::Counters,
}

impl Oracle {
    pub fn new(instance: instance::Instance, level: usize) -> Oracle {
        Oracle {
            instance,
            level,
            found: Vec::new(),
            proved: Vec::new(),
            counters: record::Counters::default(),
        }
    }

    pub fn ranked(&self, point: &point::Point, level: usize) -> solution::Rank {
        solution::Rank::new(
            vec![self.instance.value(level, point.values())],
            self.instance.amounts(point.values()),
        )
    }
}

impl acceptor::Acceptor for Oracle {
    type Witness = point::Point;

    fn accept(
        &self,
        point: &point::Point,
        _meter: &mut work::Meter,
    ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
        if !self.instance.meets(point.values()) {
            return Err(acceptor::Refusal::new());
        }

        Ok(proof::Accepted::new(
            point.clone(),
            self.ranked(point, self.level),
        ))
    }

    fn rank(&self, witness: &point::Point) -> solution::Rank {
        self.ranked(witness, self.level)
    }
}

impl hold::HoldLowering for Oracle {
    fn hold(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
        Ok(hold::Effect::new(Vec::new(), Vec::new()))
    }

    fn cap(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
        Ok(hold::Effect::new(Vec::new(), Vec::new()))
    }

    fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        (Vec::new(), Vec::new())
    }
}

impl space::Space for Oracle {}

impl record::Recorder for Oracle {
    fn count(&mut self, _tally: tally::Tally) {}

    fn time(&mut self, _span: record::Span) {}

    fn event(&mut self, _event: record::Event) {}
}

impl state::Domain for Oracle {
    type Witness = point::Point;
    type Rank = solution::Rank;
    type Method = method::Kind;

    fn rank(&self, witness: &point::Point, level: level::Id) -> Option<solution::Rank> {
        assert!(
            self.instance.meets(witness.values()),
            "{witness:?} breaks a box, a row or a record of {:?}",
            self.instance
        );

        Some(self.ranked(witness, level.slot()))
    }

    fn value(&self, rank: &solution::Rank) -> value::Value {
        rank.value().unwrap_or(value::Value::from(i128::MAX))
    }

    fn counters(&self) -> &record::Counters {
        &self.counters
    }

    fn switched(&mut self, _level: level::View) {}

    fn found(&mut self, by: method::Kind, _level: level::Id, value: value::Value) {
        self.found.push((by, value.integral().unwrap()));
    }

    fn proved(&mut self, _level: level::Id, bound: proof::Proven) {
        self.proved.push(bound);
    }

    fn fixed(&mut self, _level: level::Id, change: change::Change) {
        panic!("the member fixed {change:?}");
    }
}
