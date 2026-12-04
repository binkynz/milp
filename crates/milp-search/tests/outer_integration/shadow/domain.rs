use milp_core::certificate::proof;
use milp_core::control::tally;
use milp_core::model::{level, value};
use milp_core::space::{change, point, record, solution};
use milp_search::state;

use super::ranking;

// The state's domain for one instance: a point ranks as the oracle ranks it at the level, and every event
// and the sum of every tally are kept, with every bound the state proved, in order, beside the
// incumbent's value when it was proved.
#[derive(Clone, Debug)]
pub struct Domain<O> {
    oracle: O,
    counters: record::Counters,
    pub events: Vec<record::Event>,
    pub tally: tally::Tally,
    pub proved: Vec<(proof::Proven, Option<i128>)>,
    found: Option<i128>,
}

impl<O> Domain<O> {
    pub fn new(oracle: O) -> Domain<O> {
        Domain {
            oracle,
            counters: record::Counters::default(),
            events: Vec::new(),
            tally: tally::Tally::default(),
            proved: Vec::new(),
            found: None,
        }
    }
}

impl<O> record::Recorder for Domain<O> {
    fn count(&mut self, tally: tally::Tally) {
        self.tally = self.tally.add(tally);
    }

    fn time(&mut self, _span: record::Span) {}

    fn event(&mut self, event: record::Event) {
        self.events.push(event);
    }
}

impl<O: ranking::Ranking> state::Domain for Domain<O> {
    type Witness = point::Point;
    type Rank = solution::Rank;
    type Method = ();

    fn rank(&self, witness: &point::Point, level: level::Id) -> Option<solution::Rank> {
        Some(self.oracle.ranked(witness, level))
    }

    fn value(&self, rank: &solution::Rank) -> value::Value {
        rank.value().unwrap_or(value::Value::from(i128::MAX))
    }

    fn counters(&self) -> &record::Counters {
        &self.counters
    }

    fn switched(&mut self, _level: level::View) {}

    fn found(&mut self, _by: (), _level: level::Id, value: value::Value) {
        self.found = value.integral();
    }

    fn proved(&mut self, _level: level::Id, bound: proof::Proven) {
        self.proved.push((bound, self.found));
    }

    fn fixed(&mut self, _level: level::Id, _change: change::Change) {}
}
