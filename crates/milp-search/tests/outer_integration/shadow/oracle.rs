use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::cut::base;
use milp_core::invariant;
use milp_core::lp::boxes;
use milp_core::lp::structure::slots;
use milp_core::model::{column, level, problem, row};
use milp_core::space::{self, acceptor, hold, point, solution};

use super::{instance, ranking};

// The domain's oracle for an instance: it accepts every point that meets the rows and boxes and
// ranks it by its value, holds nothing, and proposes every row, with either sign, as a base for
// every purpose, so the standard families find cuts beside the tableau family.
#[derive(Clone, Debug)]
pub struct Oracle {
    instance: instance::Instance,
}

impl Oracle {
    pub fn new(instance: instance::Instance) -> Oracle {
        Oracle { instance }
    }

    // The best value over the points that meet the rows, found by trying every point of the
    // boxes.
    pub fn best(&self) -> Option<i128> {
        self.instance
            .points()
            .iter()
            .filter(|point| self.instance.meets(point))
            .map(|point| self.instance.value(point))
            .min()
    }
}

// The one level ranks a point by its value.
impl ranking::Ranking for Oracle {
    fn ranked(&self, point: &point::Point, _level: level::Id) -> solution::Rank {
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
        match self.instance.meets(point) {
            true => Ok(proof::Accepted::new(
                point.clone(),
                ranking::Ranking::ranked(self, point, level::Id::new(0)),
            )),
            false => Err(acceptor::Refusal::new()),
        }
    }

    fn rank(&self, witness: &point::Point) -> solution::Rank {
        ranking::Ranking::ranked(self, witness, level::Id::new(0))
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
        out: &mut Vec<base::BaseRecipe>,
        _meter: &mut work::Meter,
    ) {
        out.extend((0..self.instance.rows()).flat_map(|slot| {
            [1, -1].map(|sign| base::BaseRecipe::row(row::Id::new(slot as u32), sign))
        }));
    }

    // The bases above are read as they are, without the rows' classes.
    fn reading(&self) -> base::Reading {
        base::Reading::Own
    }
}

// The problem is the caller's own, so every fixing and point is in its columns as given.
impl space::Space for Oracle {}
