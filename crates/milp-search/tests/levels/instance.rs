use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level, problem, tie};
use milp_core::space::point;
use milp_core::testing::rng;
use milp_simplex::{column, row};

// A tiny pure integer program of two levels: small boxes, rows that a drawn point of the boxes
// meets, a first objective of few small coefficients that leaves many points tied, held for the
// second by a row of its own, a second objective that decides among those ties, and tie entries
// given as (coordinate, column, scale) for the second level's ties.
#[derive(Clone, Debug)]
pub struct Instance {
    boxes: Vec<(i64, i64)>,
    rows: Vec<(Vec<i64>, row::Range)>,
    objectives: [Vec<i64>; 2],
    tie: Vec<(u32, usize, i64)>,
}

impl Instance {
    pub fn new(
        boxes: Vec<(i64, i64)>,
        rows: Vec<(Vec<i64>, row::Range)>,
        objectives: [Vec<i64>; 2],
        tie: Vec<(u32, usize, i64)>,
    ) -> Instance {
        Instance {
            boxes,
            rows,
            objectives,
            tie,
        }
    }

    pub fn draw(seed: u64) -> Instance {
        let mut rng = rng::Rng::new(seed, 0x1E7E);
        let columns = rng.range(2, 5) as usize;
        let boxes: Vec<(i64, i64)> = (0..columns).map(|_| (0, rng.range(1, 3) as i64)).collect();
        let met: Vec<i64> = boxes
            .iter()
            .map(|(lower, upper)| lower + rng.range(0, (upper - lower) as u64) as i64)
            .collect();
        let rows = (0..rng.range(1, 4))
            .map(|_| {
                let terms: Vec<i64> = (0..columns).map(|_| rng.range(0, 5) as i64 - 1).collect();
                let activity: i64 = terms.iter().zip(&met).map(|(a, x)| a * x).sum();
                let range = match rng.range(0, 2) {
                    0 => row::Range::AtMost(activity + rng.range(0, 1) as i64),
                    1 => row::Range::AtLeast(activity - rng.range(0, 1) as i64),
                    _ => row::Range::Equal(activity),
                };
                (terms, range)
            })
            .collect();
        // Coefficients of 2 and 3 leave the root's bound short of the first incumbent by more
        // than the grid now and then, so the root loop runs once a point stands.
        let mut first: Vec<i64> = (0..columns)
            .map(|_| *[0, 2, 3, -1].get(rng.range(0, 3) as usize).unwrap())
            .collect();
        if first.iter().all(|value| *value == 0) {
            *first.first_mut().unwrap() = 2;
        }
        let second = (0..columns).map(|_| rng.range(0, 2) as i64 - 1).collect();
        let tie = (0..rng.range(0, 3))
            .map(|_| {
                (
                    rng.range(0, 1) as u32,
                    rng.range(0, columns as u64 - 1) as usize,
                    rng.range(0, 4) as i64 - 2,
                )
            })
            .collect();

        Instance::new(boxes, rows, [first, second], tie)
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
            let terms = Instance::terms(terms);
            if terms.is_empty() {
                continue;
            }
            built
                .row(
                    terms,
                    *range,
                    core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                )
                .unwrap();
        }
        let [first, second] = &self.objectives;
        let objective = built.objective(Instance::terms(first)).unwrap();
        let held = built
            .row(
                Instance::terms(first),
                row::Range::AtMost(column::Bounds::LIMIT),
                core_row::Origin::Level(level::Id::new(0)),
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
        let objective = built.objective(Instance::terms(second)).unwrap();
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
        for (slot, column, scale) in &self.tie {
            built
                .tie(tie::Entry::new(
                    tie::Coordinate::new(*slot),
                    core_column::Id::new(*column as u32),
                    *scale,
                ))
                .unwrap();
        }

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
        point.values().len() == self.boxes.len()
            && self
                .boxes
                .iter()
                .zip(point.values())
                .all(|((lower, upper), value)| lower <= value && value <= upper)
            && self.rows.iter().all(|(terms, range)| {
                let activity = Instance::dot(terms, point);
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

    // The point's value at a level, 0 or 1.
    pub fn value(&self, level: usize, point: &point::Point) -> i128 {
        Instance::dot(self.objectives.get(level).unwrap(), point)
    }

    // The point's amount at every coordinate up to the last one an entry names.
    pub fn amounts(&self, point: &point::Point) -> Vec<i64> {
        let slots = self.tie.iter().map(|(slot, _, _)| *slot + 1).max();
        let mut amounts = vec![0; slots.unwrap_or(0) as usize];
        for (slot, column, scale) in &self.tie {
            *amounts.get_mut(*slot as usize).unwrap() +=
                scale * point.values().get(*column).unwrap();
        }
        amounts
    }

    fn dot(values: &[i64], point: &point::Point) -> i128 {
        values
            .iter()
            .zip(point.values())
            .map(|(c, x)| i128::from(*c) * i128::from(*x))
            .sum()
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
