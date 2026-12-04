use std::collections::BTreeMap;

use milp_core::certificate::proof;
use milp_core::control::tally;
use milp_core::model::{level, value};
use milp_core::space::{change, point, record, solution};
use milp_search::state;

use super::oracle;

// The state's domain for one mixed program: a point ranks at a level as the oracle ranks it
// there, and of the trace only the routes the nodes were reached by and the trail's entries are
// kept.
#[derive(Clone, Debug)]
pub struct Domain {
    oracle: oracle::Oracle,
    counters: record::Counters,
    routes: BTreeMap<String, u64>,
    trailed: u64,
}

impl Domain {
    pub fn new(oracle: oracle::Oracle) -> Domain {
        Domain {
            oracle,
            counters: record::Counters::default(),
            routes: BTreeMap::new(),
            trailed: 0,
        }
    }

    pub fn routes(&self) -> &BTreeMap<String, u64> {
        &self.routes
    }

    pub fn trailed(&self) -> u64 {
        self.trailed
    }
}

impl record::Recorder for Domain {
    fn count(&mut self, tally: tally::Tally) {
        self.trailed += tally.trailed();
    }

    fn time(&mut self, _span: record::Span) {}

    fn event(&mut self, event: record::Event) {
        if let record::Event::Arrived(route) = event {
            let name = match route {
                record::Route::Jump => "jump",
                record::Route::Plunge => "plunge",
                record::Route::Resume => "resume",
                record::Route::Fallback => "fallback",
            };
            *self.routes.entry(name.to_owned()).or_insert(0) += 1;
        }
    }
}

impl state::Domain for Domain {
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

    fn found(&mut self, _by: (), _level: level::Id, _value: value::Value) {}

    fn proved(&mut self, _level: level::Id, _bound: proof::Proven) {}

    fn fixed(&mut self, _level: level::Id, _change: change::Change) {}
}
