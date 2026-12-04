use milp_core::certificate::proof;
use milp_core::control::{tally, work};
use milp_core::cut::base;
use milp_core::invariant;
use milp_core::lp::boxes;
use milp_core::lp::structure::slots;
use milp_core::model::{column, level, problem, row, value};
use milp_core::space::{self, acceptor, change, hold, point, record, solution};
use milp_search::state;

// The oracle and the state's domain for the program min −100·x + s − 3·y over x binary and s, y
// in [0, 10] with s + y ≤ 6, which knows nothing of the family: it takes every point meeting
// those boxes and that row, ranked by the objective as stated.
#[derive(Clone, Debug, Default)]
pub struct Plain {
    counters: record::Counters,
}

impl Plain {
    pub const WIDE: i64 = 1 << 20;

    pub fn value(point: &point::Point) -> Option<i128> {
        match point.values() {
            [x, s, y]
                if (0..=1).contains(x) && (0..=Plain::WIDE).contains(s) && (0..=10).contains(y) =>
            {
                (s + y <= 6).then(|| i128::from(-100 * x + s - 3 * y))
            }
            _ => None,
        }
    }

    fn ranked(point: &point::Point) -> solution::Rank {
        solution::Rank::new(vec![Plain::value(point).unwrap_or(i128::MAX)], Vec::new())
    }
}

impl acceptor::Acceptor for Plain {
    type Witness = point::Point;

    fn accept(
        &self,
        point: &point::Point,
        _meter: &mut work::Meter,
    ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
        match Plain::value(point) {
            Some(_) => Ok(proof::Accepted::new(point.clone(), Plain::ranked(point))),
            None => Err(acceptor::Refusal::new()),
        }
    }

    fn rank(&self, witness: &point::Point) -> solution::Rank {
        Plain::ranked(witness)
    }
}

impl hold::HoldLowering for Plain {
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

impl base::BaseSource for Plain {
    fn bases(
        &self,
        _purpose: base::BasePurpose,
        _problem: &problem::MipProblem,
        _slots: &slots::Slots,
        _boxes: &boxes::Boxes,
        _out: &mut Vec<base::BaseRecipe>,
        _meter: &mut work::Meter,
    ) {
    }

    fn reading(&self) -> base::Reading {
        base::Reading::Own
    }
}

impl space::Space for Plain {}

impl record::Recorder for Plain {
    fn count(&mut self, _tally: tally::Tally) {}

    fn time(&mut self, _span: record::Span) {}

    fn event(&mut self, _event: record::Event) {}
}

impl state::Domain for Plain {
    type Witness = point::Point;
    type Rank = solution::Rank;
    type Method = ();

    fn rank(&self, witness: &point::Point, _level: level::Id) -> Option<solution::Rank> {
        Some(Plain::ranked(witness))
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
