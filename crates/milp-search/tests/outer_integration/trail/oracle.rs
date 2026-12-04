use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::cut::base;
use milp_core::invariant;
use milp_core::lp::boxes;
use milp_core::lp::structure::slots;
use milp_core::model::{column, level, problem, row};
use milp_core::space::{self, acceptor, hold, point, solution};
use milp_core::testing::mixed;

// The domain's oracle for a mixed program: it accepts every point that meets the rows and boxes
// and ranks it at a level by its value there. Its holds lower to nothing beyond the level rows;
// its cap at a value lowers the level's own row to it and each positively costed column's upper
// bound to what the value leaves it over the other columns' least, counting the caps that lower
// anything. It proposes no cut bases.
#[derive(Clone, Debug)]
pub struct Oracle {
    mixed: mixed::Mixed,
    rows: Vec<Option<row::Id>>,
    capped: Arc<AtomicU64>,
}

impl Oracle {
    pub fn new(mixed: mixed::Mixed) -> Oracle {
        match mixed.problem() {
            Some(problem) => Oracle::over(mixed, &problem),
            None => Oracle {
                mixed,
                rows: Vec::new(),
                capped: Arc::new(AtomicU64::new(0)),
            },
        }
    }

    // Over the problem solved, whose level rows it caps: one with rows added before them.
    pub fn over(mixed: mixed::Mixed, problem: &problem::MipProblem) -> Oracle {
        let rows = (0..mixed.objectives.len())
            .map(|slot| {
                problem
                    .objectives()
                    .level(level::Id::new(slot as u32))?
                    .row()
            })
            .collect();

        Oracle {
            mixed,
            rows,
            capped: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn capped(&self) -> u64 {
        self.capped.load(Ordering::Relaxed)
    }

    // Each positively costed integer column at the level, with its cost and box.
    fn costed(&self, level: level::Id) -> Vec<(usize, i128, (i64, i64))> {
        let terms = self
            .mixed
            .objectives
            .get(level.slot())
            .cloned()
            .unwrap_or_default();
        terms
            .iter()
            .zip(&self.mixed.integers)
            .enumerate()
            .filter(|(_, (cost, _))| **cost > 0)
            .map(|(slot, (cost, boxed))| (slot, i128::from(*cost), *boxed))
            .collect()
    }

    // The level's own row, when a later level follows it.
    fn row(&self, level: level::Id) -> Option<row::Id> {
        self.rows.get(level.slot()).copied().flatten()
    }

    pub fn last(&self) -> level::Id {
        level::Id::new(self.mixed.objectives.len().saturating_sub(1) as u32)
    }

    pub fn ranked(&self, point: &point::Point, level: level::Id) -> solution::Rank {
        let value = self
            .mixed
            .values(point.values())
            .get(level.slot())
            .copied()
            .unwrap();
        solution::Rank::new(vec![value], Vec::new())
    }
}

impl acceptor::Acceptor for Oracle {
    type Witness = point::Point;

    fn accept(
        &self,
        point: &point::Point,
        _meter: &mut work::Meter,
    ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
        match self.mixed.meets(point) {
            true => Ok(proof::Accepted::new(
                point.clone(),
                self.ranked(point, self.last()),
            )),
            false => Err(acceptor::Refusal::new()),
        }
    }

    fn rank(&self, witness: &point::Point) -> solution::Rank {
        self.ranked(witness, self.last())
    }
}

impl hold::HoldLowering for Oracle {
    fn hold(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
        Ok(hold::Effect::new(Vec::new(), Vec::new()))
    }

    fn cap(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        let terms = self
            .mixed
            .objectives
            .get(level.slot())
            .cloned()
            .unwrap_or_default();
        let least: i128 = terms
            .iter()
            .zip(&self.mixed.integers)
            .map(|(cost, (lower, upper))| {
                (i128::from(*cost) * i128::from(*lower)).min(i128::from(*cost) * i128::from(*upper))
            })
            .sum();
        let boxes: Vec<(column::Id, i128)> = self
            .costed(level)
            .into_iter()
            .filter_map(|(slot, cost, (lower, upper))| {
                let others = least - cost * i128::from(lower);
                let most = (value - others).div_euclid(cost).max(i128::from(lower));
                (most < i128::from(upper)).then(|| (column::Id::new(slot as u32), most))
            })
            .collect();
        let ranges: Vec<(row::Id, i128)> = self
            .row(level)
            .map(|row| (row, value))
            .into_iter()
            .collect();
        if !boxes.is_empty() || !ranges.is_empty() {
            self.capped.fetch_add(1, Ordering::Relaxed);
        }

        Ok(hold::Effect::new(boxes, ranges))
    }

    fn support(&self, level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        (
            self.costed(level)
                .into_iter()
                .map(|(slot, _, _)| column::Id::new(slot as u32))
                .collect(),
            self.row(level).into_iter().collect(),
        )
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
