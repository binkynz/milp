//! An oracle that refuses some integral points so neighbourhood shadow runs can verify state preservation.

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::cut::base;
use milp_core::invariant;
use milp_core::model::{column, level, row};
use milp_core::space::{self, acceptor, hold, point, solution};
use milp_core::testing::mixed;

// Accepts every point of a mixed program whose first integer column is not at `refuse`, as its
// integer columns' values, ranked by their value at each level; one that is, it refuses naming a
// choice. Holding a level changes no box or range beyond the level's own row.
#[derive(Clone, Debug)]
pub struct Oracle {
    pub mixed: mixed::Mixed,
    pub refuse: Option<i64>,
}

impl acceptor::Acceptor for Oracle {
    type Witness = Vec<i64>;

    fn accept(
        &self,
        point: &point::Point,
        _meter: &mut work::Meter,
    ) -> Result<proof::Accepted<Vec<i64>>, acceptor::Refusal> {
        let witness: Vec<i64> = point
            .values()
            .iter()
            .take(self.mixed.integers.len())
            .copied()
            .collect();
        if self.refuse.is_some() && witness.first().copied() == self.refuse {
            return Err(acceptor::Refusal::new());
        }
        let rank = self.rank(&witness);

        Ok(proof::Accepted::new(witness, rank))
    }

    fn rank(&self, witness: &Vec<i64>) -> solution::Rank {
        solution::Rank::new(self.mixed.values(witness), Vec::new())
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

impl base::BaseSource for Oracle {}

// The problem is the caller's own, so every fixing and point is in its columns as given.
impl space::Space for Oracle {}
