use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::cut::base;
use milp_core::invariant;
use milp_core::lp::boxes;
use milp_core::lp::structure::slots;
use milp_core::model::{column, level, problem, row};
use milp_core::space::{self, acceptor, hold, point, solution};

use super::{ranking, tiered};

// The oracle of a two-level instance: it accepts every point that meets the rows and boxes and
// ranks it at a level by its value there. Holding or capping a level at a value lowers the upper
// side of that level's problem row to the value, so a level that opens under an incumbent runs
// with a problem row narrower than at its start. It proposes no cut bases.
#[derive(Clone, Debug)]
pub struct Capping {
    tiered: tiered::Tiered,
}

impl Capping {
    pub fn new(tiered: tiered::Tiered) -> Capping {
        Capping { tiered }
    }

    // A point that meets the rows with the greatest first-level value, the first in the boxes'
    // order among equals: the incumbent a run starts from, so the first level opens capped.
    pub fn worst(&self) -> Option<point::Point> {
        self.tiered
            .points()
            .into_iter()
            .filter(|point| self.tiered.meets(point))
            .max_by_key(|point| self.tiered.value(level::Id::new(0), point))
    }
}

impl ranking::Ranking for Capping {
    fn ranked(&self, point: &point::Point, level: level::Id) -> solution::Rank {
        solution::Rank::new(vec![self.tiered.value(level, point)], Vec::new())
    }
}

impl acceptor::Acceptor for Capping {
    type Witness = point::Point;

    fn accept(
        &self,
        point: &point::Point,
        _meter: &mut work::Meter,
    ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
        match self.tiered.meets(point) {
            true => Ok(proof::Accepted::new(
                point.clone(),
                ranking::Ranking::ranked(self, point, level::Id::new(1)),
            )),
            false => Err(acceptor::Refusal::new()),
        }
    }

    fn rank(&self, witness: &point::Point) -> solution::Rank {
        ranking::Ranking::ranked(self, witness, level::Id::new(1))
    }
}

impl hold::HoldLowering for Capping {
    fn hold(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        Ok(hold::Effect::new(
            Vec::new(),
            vec![(self.tiered.level_row(level), value)],
        ))
    }

    fn cap(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.hold(level, value)
    }

    fn support(&self, level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        (Vec::new(), vec![self.tiered.level_row(level)])
    }
}

impl base::BaseSource for Capping {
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
impl space::Space for Capping {}
