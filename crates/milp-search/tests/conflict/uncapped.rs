use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::cut::base;
use milp_core::invariant;
use milp_core::lp::boxes;
use milp_core::lp::structure::slots;
use milp_core::model::{column, level, problem, row};
use milp_core::space::{self, acceptor, hold, point, solution};

use crate::{capping, ranking};

// The capping oracle with a cap that lowers nothing: a level that opens under an incumbent then
// has only the engine's cutoff against it, so its LPs end past the cutoff where the capped ones
// end with no point.
#[derive(Clone, Debug)]
pub struct Uncapped {
    inner: capping::Capping,
}

impl Uncapped {
    pub fn new(inner: capping::Capping) -> Uncapped {
        Uncapped { inner }
    }
}

impl ranking::Ranking for Uncapped {
    fn ranked(&self, point: &point::Point, level: level::Id) -> solution::Rank {
        self.inner.ranked(point, level)
    }
}

impl acceptor::Acceptor for Uncapped {
    type Witness = point::Point;

    fn accept(
        &self,
        point: &point::Point,
        meter: &mut work::Meter,
    ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
        self.inner.accept(point, meter)
    }

    fn rank(&self, witness: &point::Point) -> solution::Rank {
        acceptor::Acceptor::rank(&self.inner, witness)
    }
}

impl hold::HoldLowering for Uncapped {
    fn hold(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.inner.hold(level, value)
    }

    fn cap(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
        Ok(hold::Effect::new(Vec::new(), Vec::new()))
    }

    fn support(&self, level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        self.inner.support(level)
    }
}

impl base::BaseSource for Uncapped {
    fn bases(
        &self,
        purpose: base::BasePurpose,
        problem: &problem::MipProblem,
        slots: &slots::Slots,
        boxes: &boxes::Boxes,
        out: &mut Vec<base::BaseRecipe>,
        meter: &mut work::Meter,
    ) {
        self.inner.bases(purpose, problem, slots, boxes, out, meter);
    }

    fn reading(&self) -> base::Reading {
        self.inner.reading()
    }
}

impl space::Space for Uncapped {}
