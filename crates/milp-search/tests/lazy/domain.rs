use milp_core::certificate::proof;
use milp_core::control::tally;
use milp_core::model::{level, value};
use milp_core::space::{change, lazy, point, record, solution};
use milp_search::state;

use crate::oracle;

// The state's domain for one instance: a point ranks by its objective value, and of the trace
// only the families' rejections are kept, by where the candidate came from.
#[derive(Clone, Debug)]
pub struct Domain {
    oracle: oracle::Oracle,
    counters: record::Counters,
    rejected: Vec<lazy::Source>,
}

impl Domain {
    pub fn new(oracle: oracle::Oracle) -> Domain {
        Domain {
            oracle,
            counters: record::Counters::default(),
            rejected: Vec::new(),
        }
    }

    // How many rejections came from a node's own point.
    pub fn at_nodes(&self) -> usize {
        self.rejected
            .iter()
            .filter(|source| **source == lazy::Source::Node)
            .count()
    }
}

impl record::Recorder for Domain {
    fn count(&mut self, _tally: tally::Tally) {}

    fn time(&mut self, _span: record::Span) {}

    fn event(&mut self, event: record::Event) {
        if let record::Event::Lazy { source, .. } = event {
            self.rejected.push(source);
        }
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
