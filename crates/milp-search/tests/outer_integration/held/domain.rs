use milp_core::certificate::proof;
use milp_core::control::tally;
use milp_core::model::{level, value};
use milp_core::space::{change, point, record, solution};
use milp_search::state;

use super::oracle;

// The state's domain for one instance: a point ranks as the oracle ranks it, and every event
// and the sum of every tally are kept.
#[derive(Clone, Debug)]
pub struct Domain {
    oracle: oracle::Oracle,
    counters: record::Counters,
    pub events: Vec<record::Event>,
    pub tally: tally::Tally,
}

impl Domain {
    pub fn new(oracle: oracle::Oracle) -> Domain {
        Domain {
            oracle,
            counters: record::Counters::default(),
            events: Vec::new(),
            tally: tally::Tally::default(),
        }
    }
}

impl record::Recorder for Domain {
    fn count(&mut self, tally: tally::Tally) {
        self.tally = self.tally.add(tally);
    }

    fn time(&mut self, _span: record::Span) {}

    fn event(&mut self, event: record::Event) {
        self.events.push(event);
    }
}

impl state::Domain for Domain {
    type Witness = point::Point;
    type Rank = solution::Rank;
    type Method = ();

    fn rank(&self, witness: &point::Point, _level: level::Id) -> Option<solution::Rank> {
        Some(self.oracle.ranked(witness))
    }

    fn value(&self, rank: &solution::Rank) -> value::Value {
        rank.value().unwrap_or(value::Value::from(i128::MAX))
    }

    fn counters(&self) -> &record::Counters {
        &self.counters
    }

    fn switched(&mut self, _level: level::View) {}

    fn found(&mut self, _by: (), _level: level::Id, _value: value::Value) {}

    fn proved(&mut self, _level: level::Id, _bound: proof::Proven) {}

    fn fixed(&mut self, _level: level::Id, _change: change::Change) {}
}
