use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::cut::base;
use milp_core::invariant;
use milp_core::lp::boxes;
use milp_core::lp::structure::slots;
use milp_core::model::{column, level, problem, row};
use milp_core::space::{self, acceptor, hold, point, solution};

use crate::instance;

// The domain's oracle for an instance: it accepts every point that meets the rows and boxes and
// ranks it at a level by its value there, then, at the last level, by its amount at each tie
// coordinate. Its holds and caps lower to nothing beyond the level row, and it proposes no cut
// bases.
#[derive(Clone, Debug)]
pub struct Oracle {
    instance: instance::Instance,
}

impl Oracle {
    pub fn new(instance: instance::Instance) -> Oracle {
        Oracle { instance }
    }

    // The point's whole key: its value at the first level, then its rank at the second, its value
    // there and then its amounts in the rank's own order.
    pub fn key(&self, point: &point::Point) -> (i128, solution::Rank) {
        (
            self.instance.value(0, point),
            self.ranked(point, level::Id::new(1)),
        )
    }

    // The least key over the points that meet the rows, found by trying every point of the
    // boxes.
    pub fn best(&self) -> Option<(i128, solution::Rank)> {
        self.instance
            .points()
            .iter()
            .filter(|point| self.instance.meets(point))
            .map(|point| self.key(point))
            .min()
    }

    // A point that meets the rows with the greatest first-level value, the first in the boxes'
    // order among equals: an incumbent a run starts from, so its first level's root loop runs
    // with a cutoff short of the root's bound.
    pub fn worst(&self) -> Option<point::Point> {
        self.instance
            .points()
            .into_iter()
            .filter(|point| self.instance.meets(point))
            .max_by_key(|point| self.instance.value(0, point))
    }

    pub fn ranked(&self, point: &point::Point, level: level::Id) -> solution::Rank {
        match level.get() {
            0 => solution::Rank::new(vec![self.instance.value(0, point)], Vec::new()),
            _ => solution::Rank::new(
                vec![self.instance.value(1, point)],
                self.instance.amounts(point),
            ),
        }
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
                self.ranked(point, level::Id::new(1)),
            )),
            false => Err(acceptor::Refusal::new()),
        }
    }

    // The tie order is walked at the last level alone.
    fn rank(&self, witness: &point::Point) -> solution::Rank {
        self.ranked(witness, level::Id::new(1))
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

// The problem is the caller's own, so every fixing and point is in its columns as given.
impl space::Space for Oracle {}
