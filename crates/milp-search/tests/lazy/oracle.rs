use std::collections::BTreeSet;

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::cut::base;
use milp_core::invariant;
use milp_core::lp::boxes;
use milp_core::lp::structure::slots;
use milp_core::model::{column, level, problem, row};
use milp_core::space::{self, acceptor, hold, point, solution};

use crate::instance;

// The domain's oracle for an instance, which knows nothing of its families: a point is an
// answer when it meets the rows and boxes and its binaries are not a pattern it refuses, ranked
// by the objective as the program states it. So a point a family should have rejected, or
// completed, would be taken at a value below the true one, and the search's answer would beat
// enumeration's.
#[derive(Clone, Debug)]
pub struct Oracle {
    instance: instance::Instance,
    refused: BTreeSet<Vec<i64>>,
}

impl Oracle {
    pub fn new(instance: instance::Instance, refused: BTreeSet<Vec<i64>>) -> Oracle {
        Oracle { instance, refused }
    }

    pub fn accepts(&self, point: &point::Point) -> bool {
        self.instance.meets(point) && !self.refused.contains(&self.instance.pattern(point))
    }

    // The least true value over the assignments the rows, the families and the refusals allow,
    // found by trying every assignment of the binaries.
    pub fn best(&self) -> Option<i128> {
        self.instance
            .assignments()
            .iter()
            .filter(|point| self.accepts(point))
            .filter_map(|point| self.instance.true_value(point))
            .min()
    }

    pub fn ranked(&self, point: &point::Point) -> solution::Rank {
        solution::Rank::new(vec![self.instance.value(point)], Vec::new())
    }
}

impl acceptor::Acceptor for Oracle {
    type Witness = point::Point;

    fn accept(
        &self,
        point: &point::Point,
        _meter: &mut work::Meter,
    ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
        match self.accepts(point) {
            true => Ok(proof::Accepted::new(point.clone(), self.ranked(point))),
            false => Err(acceptor::Refusal::new()),
        }
    }

    fn rank(&self, witness: &point::Point) -> solution::Rank {
        self.ranked(witness)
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

impl base::BaseSource for Oracle {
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

impl space::Space for Oracle {}
