use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level, priority, problem};
use milp_core::space::point;
use milp_core::testing::rng;
use milp_simplex::{column, row};

// A small fixed-charge program whose rows are mostly variable upper bounds: two or three binaries,
// each opening one or two integer amounts boxed up to two, every amount tied to its binary by
// a·x − u·y ≤ 0, often with a box past u/a so the binary's box does not imply the row; now and
// then the row's complemented form x + u·y ≤ u or one with a right side of one instead, which are
// never held out; a covering row over the amounts, and an objective that pays for each binary
// and rewards amounts, so the LP leans on the variable upper bound rows. Small enough that every
// point of the boxes can be tried.
#[derive(Clone, Debug)]
pub struct Instance {
    boxes: Vec<(i64, i64)>,
    rows: Vec<(Vec<(usize, i64)>, row::Range)>,
    objective: Vec<i64>,
}

impl Instance {
    pub fn draw(seed: u64) -> Instance {
        let mut rng = rng::Rng::new(seed, 0x51A7);
        let binaries = rng.range(2, 3) as usize;
        let mut boxes: Vec<(i64, i64)> = vec![(0, 1); binaries];
        let mut objective: Vec<i64> = (0..binaries).map(|_| rng.range(1, 9) as i64).collect();
        let mut rows: Vec<(Vec<(usize, i64)>, row::Range)> = Vec::new();
        let mut amounts: Vec<usize> = Vec::new();
        for y in 0..binaries {
            for _ in 0..rng.range(1, 2) {
                let x = boxes.len();
                boxes.push((0, 1 + rng.range(0, 1) as i64));
                objective.push(-(rng.range(1, 5) as i64));
                amounts.push(x);
                let a = 1 + rng.range(0, 1) as i64;
                let u = 1 + rng.range(0, 5) as i64;
                let row = match rng.range(0, 9) {
                    0 => (vec![(x, a), (y, u)], row::Range::AtMost(u)),
                    1 => (vec![(x, a), (y, -u)], row::Range::AtMost(1)),
                    2 => (vec![(x, -a), (y, u)], row::Range::AtLeast(0)),
                    _ => (vec![(x, a), (y, -u)], row::Range::AtMost(0)),
                };
                rows.push(row);
            }
        }
        let demand = rng.range(0, amounts.len() as u64) as i64;
        rows.push((
            amounts.iter().map(|x| (*x, 1)).collect(),
            row::Range::AtLeast(demand),
        ));

        Instance {
            boxes,
            rows,
            objective,
        }
    }

    pub fn rows(&self) -> usize {
        self.rows.len()
    }

    pub fn problem(&self) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        for (lower, upper) in &self.boxes {
            built
                .column(
                    column::Bounds::new(*lower, *upper).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
        }
        for (slot, (terms, range)) in self.rows.iter().enumerate() {
            let mut terms: Vec<(core_column::Id, i64)> = terms
                .iter()
                .map(|(column, value)| (core_column::Id::new(*column as u32), *value))
                .collect();
            terms.sort();
            built
                .row(
                    terms,
                    *range,
                    core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                )
                .unwrap();
        }
        let objective = built
            .objective(
                self.objective
                    .iter()
                    .enumerate()
                    .filter(|(_, value)| **value != 0)
                    .map(|(slot, value)| (core_column::Id::new(slot as u32), *value))
                    .collect(),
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
            .priorities(vec![Some(priority::Class::new(0)); self.boxes.len()], None)
            .unwrap();

        built.build()
    }

    // Every point of the boxes, in lexicographic order.
    pub fn points(&self) -> Vec<point::Point> {
        self.boxes
            .iter()
            .fold(vec![Vec::new()], |points, (lower, upper)| {
                points
                    .iter()
                    .flat_map(|point| {
                        (*lower..=*upper).map(move |value| {
                            let mut longer = point.clone();
                            longer.push(value);
                            longer
                        })
                    })
                    .collect()
            })
            .into_iter()
            .map(point::Point::new)
            .collect()
    }

    pub fn meets(&self, point: &point::Point) -> bool {
        let values = point.values();
        let inside = values.len() == self.boxes.len()
            && self
                .boxes
                .iter()
                .zip(values)
                .all(|((lower, upper), value)| lower <= value && value <= upper);

        inside
            && self.rows.iter().all(|(terms, range)| {
                let activity: i128 = terms
                    .iter()
                    .map(|(column, a)| {
                        i128::from(*a) * i128::from(values.get(*column).copied().unwrap_or(0))
                    })
                    .sum();
                match range {
                    row::Range::AtMost(upper) => activity <= i128::from(*upper),
                    row::Range::AtLeast(lower) => activity >= i128::from(*lower),
                    row::Range::Equal(value) => activity == i128::from(*value),
                    row::Range::Between(between) => {
                        i128::from(between.lower()) <= activity
                            && activity <= i128::from(between.upper())
                    }
                }
            })
    }

    pub fn value(&self, point: &point::Point) -> i128 {
        self.objective
            .iter()
            .zip(point.values())
            .map(|(c, x)| i128::from(*c) * i128::from(*x))
            .sum()
    }
}
