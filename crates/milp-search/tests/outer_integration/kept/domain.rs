//! A state's domain that ranks a witness by its integer columns' value at the level, because the test reads the state's incumbent against enumeration and needs nothing else kept.

use milp_core::certificate::proof;
use milp_core::control::tally;
use milp_core::model::{level, value};
use milp_core::space::{change, record};
use milp_core::testing::mixed;
use milp_search::portfolio::method;
use milp_search::state;

// Ranks a witness, a mixed program's integer values, by its value at the level, and keeps
// nothing of what the state takes in.
pub struct Domain {
    pub mixed: mixed::Mixed,
    pub counters: record::Counters,
}

impl record::Recorder for Domain {
    fn count(&mut self, _tally: tally::Tally) {}

    fn time(&mut self, _span: record::Span) {}

    fn event(&mut self, _event: record::Event) {}
}

impl state::Domain for Domain {
    type Witness = Vec<i64>;
    type Rank = i128;
    type Method = method::Kind;

    fn rank(&self, witness: &Vec<i64>, level: level::Id) -> Option<i128> {
        self.mixed.values(witness).get(level.slot()).copied()
    }

    fn value(&self, rank: &i128) -> value::Value {
        value::Value::from(*rank)
    }

    fn counters(&self) -> &record::Counters {
        &self.counters
    }

    fn switched(&mut self, _level: level::View) {}

    fn found(&mut self, _by: method::Kind, _level: level::Id, _value: value::Value) {}

    fn proved(&mut self, _level: level::Id, _bound: proof::Proven) {}

    fn fixed(&mut self, _level: level::Id, _change: change::Change) {}
}
