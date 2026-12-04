//! An oracle whose witness is a point's integer columns and whose rank is their value at each level, because a point kept in the caller's columns must still say exactly what its witness claims.

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::invariant;
use milp_core::model::{column, level, row};
use milp_core::space::{self, acceptor, hold, point, solution};
use milp_core::testing::mixed;

// Accepts every point of a mixed program, as its integer columns' values, ranked by their value
// at each level. Holding a level changes no box or range beyond the level's own row.
#[derive(Clone, Debug)]
pub struct Oracle {
    pub mixed: mixed::Mixed,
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

// The problem is the caller's own, so every fixing and point is in its columns as given.
impl space::Space for Oracle {}
