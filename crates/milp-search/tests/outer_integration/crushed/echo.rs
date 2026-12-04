//! A domain that accepts every point as it is, because the test reads back the point the wrapper hands its domain.

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::space::{acceptor, point, solution};

// Accepts every point and hands it back as its witness.
pub struct Echo;

impl acceptor::Acceptor for Echo {
    type Witness = point::Point;

    fn accept(
        &self,
        point: &point::Point,
        _meter: &mut work::Meter,
    ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
        Ok(proof::Accepted::new(
            point.clone(),
            solution::Rank::new(Vec::<i128>::new(), Vec::new()),
        ))
    }

    fn rank(&self, _witness: &point::Point) -> solution::Rank {
        solution::Rank::new(Vec::<i128>::new(), Vec::new())
    }
}
