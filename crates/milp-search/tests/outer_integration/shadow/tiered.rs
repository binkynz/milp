use milp_core::model::column as core_column;
use milp_core::model::{builder, level, priority, problem, row};
use milp_core::space::point;
use milp_core::testing::rng;
use milp_simplex::{column, row as engine_row};

use super::instance;

// A small pure integer program of two levels over the same columns, rows and boxes as a drawn
// one-level instance: its objective first, held for the second by a row of its own, then a
// second objective of mixed signs. Each level's objective is also a problem row, open above, so a
// cap at either level narrows a problem row the level's proofs can put a multiplier on.
#[derive(Clone, Debug)]
pub struct Tiered {
    base: instance::Instance,
    second: Vec<i64>,
}

impl Tiered {
    // None when the drawn first objective is zero, which leaves its level row no terms.
    pub fn draw(seed: u64) -> Option<Tiered> {
        let base = instance::Instance::draw(seed);
        if base.objective_terms().is_empty() {
            return None;
        }
        let mut rng = rng::Rng::new(seed, 0x71E2);
        let mut second: Vec<i64> = (0..base.columns())
            .map(|_| rng.range(0, 12) as i64 - 6)
            .collect();
        if second.iter().all(|value| *value == 0) {
            *second.first_mut().unwrap() = -3;
        }

        Some(Tiered { base, second })
    }

    // The problem row of a level's objective: after the drawn rows, the first level's then the
    // second's.
    pub fn level_row(&self, level: level::Id) -> row::Id {
        row::Id::new(self.base.rows() as u32 + level.get())
    }

    pub fn problem(&self) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        self.base.columns_into(&mut built);
        self.base.rows_into(&mut built);
        let first = self.base.objective_terms();
        let second = Tiered::terms(&self.second);
        let objective = built.objective(first.clone()).unwrap();
        let held = built
            .row(
                first,
                engine_row::Range::AtMost(column::Bounds::LIMIT),
                row::Origin::Level(level::Id::new(0)),
            )
            .unwrap();
        built
            .level(level::Level::new(
                objective,
                0,
                Some(1),
                level::Rule::Exact,
                Some(held),
                level::Position::Earlier,
            ))
            .unwrap();
        let objective = built.objective(second.clone()).unwrap();
        built
            .row(
                second,
                engine_row::Range::AtMost(column::Bounds::LIMIT),
                row::Origin::Model(row::Tag::new(self.base.rows() as u32 + 1)),
            )
            .unwrap();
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
        built
            .priorities(
                vec![Some(priority::Class::new(0)); self.base.columns()],
                None,
            )
            .unwrap();

        built.build()
    }

    pub fn points(&self) -> Vec<point::Point> {
        self.base.points()
    }

    // Whether a point meets the drawn rows and boxes; the level rows, open above, add nothing.
    pub fn meets(&self, point: &point::Point) -> bool {
        self.base.meets(point)
    }

    // The point's value at a level, 0 or 1.
    pub fn value(&self, level: level::Id, point: &point::Point) -> i128 {
        match level.get() {
            0 => self.base.value(point),
            _ => self
                .second
                .iter()
                .zip(point.values())
                .map(|(c, x)| i128::from(*c) * i128::from(*x))
                .sum(),
        }
    }

    fn terms(values: &[i64]) -> Vec<(core_column::Id, i64)> {
        values
            .iter()
            .enumerate()
            .filter(|(_, value)| **value != 0)
            .map(|(slot, value)| (core_column::Id::new(slot as u32), *value))
            .collect()
    }
}
