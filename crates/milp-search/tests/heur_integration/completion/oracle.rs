//! An oracle whose witness is a point's integer columns and whose rank is their value at each level, because a completion must hand the evaluator a point that keeps exactly that witness.

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::space::{acceptor, point, solution};
use milp_core::testing::mixed;

// Accepts every point of a mixed program, as its integer columns' values, ranked by their value at
// each level, which is what the program's levels read.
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
