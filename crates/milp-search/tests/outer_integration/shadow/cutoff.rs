use std::sync::Arc;

use milp_core::lp::{self, domain, formulation};
use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level};
use milp_core::testing::rng;
use milp_search::tree::shadow;
use milp_simplex::{column, outcome, row, solve};

// An integer program of sixteen columns in [0, 3], eight to twelve rows of mixed signs a drawn
// point meets within three, and costs of mixed signs, built into a node LP with its objective
// active: large enough that a cutoff well below its bound stops the LP before its optimum.
pub struct Cutoff {
    rows: Vec<(Vec<i64>, row::Range)>,
    costs: Vec<i64>,
}

impl Cutoff {
    pub const COLUMNS: usize = 16;

    pub fn draw(seed: u64) -> Cutoff {
        let mut rng = rng::Rng::new(seed, 0x5AD0);
        let met: Vec<i64> = (0..Cutoff::COLUMNS)
            .map(|_| rng.range(0, 2) as i64)
            .collect();
        let rows = (0..rng.range(8, 12))
            .map(|_| {
                let terms: Vec<i64> = (0..Cutoff::COLUMNS)
                    .map(|_| rng.range(0, 10) as i64 - 5)
                    .collect();
                let activity: i64 = terms.iter().zip(&met).map(|(a, x)| a * x).sum();
                let range = match rng.range(0, 1) {
                    0 => row::Range::AtLeast(activity - rng.range(0, 3) as i64),
                    _ => row::Range::AtMost(activity + rng.range(0, 3) as i64),
                };
                (terms, range)
            })
            .collect();
        let costs = (0..Cutoff::COLUMNS)
            .map(|_| rng.range(0, 10) as i64 - 4)
            .collect();

        Cutoff { rows, costs }
    }

    pub fn lp(&self) -> lp::NodeLp {
        let dense = |values: &[i64]| -> Vec<(core_column::Id, i64)> {
            values
                .iter()
                .enumerate()
                .filter(|(_, value)| **value != 0)
                .map(|(slot, value)| (core_column::Id::new(slot as u32), *value))
                .collect()
        };
        let mut built = builder::Builder::new();
        for _ in 0..Cutoff::COLUMNS {
            built
                .column(
                    column::Bounds::new(0, 3).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
        }
        for (slot, (terms, range)) in self.rows.iter().enumerate() {
            built
                .row(
                    dense(terms),
                    *range,
                    core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                )
                .unwrap();
        }
        let objective = built.objective(dense(&self.costs)).unwrap();
        built
            .level(level::Level::new(
                objective,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let mut lp =
            lp::NodeLp::new(formulation::Formulation::new(Arc::new(built.build())).unwrap());
        let objective = lp.formulation().objective(level::Id::new(0)).unwrap().id();
        lp.engine_mut().activate(objective).unwrap();

        lp
    }

    // The LP's optimum rounded up, when it has one.
    pub fn bound(&self) -> Option<i128> {
        let mut lp = self.lp();
        match Cutoff::solve(&mut lp, None) {
            outcome::Outcome::Optimal(view) => view.safe().unwrap()?.value().ceil(),
            _ => None,
        }
    }

    // The row the engine's multipliers make with the objective at or below `cutoff`, when the
    // LP stops at the cutoff, and the margin by which the boxes miss it.
    pub fn proof(&self, cutoff: i64) -> Option<(Vec<(usize, i128)>, i128, i128)> {
        let mut lp = self.lp();
        if !matches!(
            Cutoff::solve(&mut lp, Some(cutoff)),
            outcome::Outcome::Cutoff(_)
        ) {
            return None;
        }
        let (_, listed) = lp.engine().multipliers().unwrap();
        let listed = listed.to_vec();
        let objective = lp.formulation().objective(level::Id::new(0)).unwrap().id();
        let (terms, beta) = shadow::Aggregate::new(&lp)
            .row(
                &listed
                    .iter()
                    .map(milp_core::cut::conflict::Multiplier::from)
                    .collect::<Vec<_>>(),
                Some((objective, cutoff)),
            )
            .unwrap();
        let boxes =
            domain::Domain::read(lp.engine(), lp.formulation().map(), lp.trail().steering())
                .unwrap();
        let validity = lp.formulation().problem().validity();
        let margin = shadow::Learned::new(terms.clone(), beta, validity)
            .margin(&boxes)
            .unwrap();

        Some((
            terms.iter().map(|(id, g)| (id.slot(), *g)).collect(),
            beta,
            margin,
        ))
    }

    // Whether a point, anywhere, meets every row and costs at most `cutoff`.
    pub fn within(&self, point: &[i64], cutoff: i64) -> bool {
        let dot = |terms: &[i64]| -> i64 { terms.iter().zip(point).map(|(a, x)| a * x).sum() };

        dot(&self.costs) <= cutoff
            && self.rows.iter().all(|(terms, range)| match range {
                row::Range::AtLeast(lower) => dot(terms) >= *lower,
                row::Range::AtMost(upper) => dot(terms) <= *upper,
                _ => unreachable!("only one-sided rows are drawn"),
            })
    }

    fn solve(lp: &mut lp::NodeLp, cutoff: Option<i64>) -> outcome::Outcome<'_> {
        lp.engine_mut()
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(1_000),
                },
                cutoff,
                bound: solve::Bound::Asked,
            })
            .unwrap()
    }
}
