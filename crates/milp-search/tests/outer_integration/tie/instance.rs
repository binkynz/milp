use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level, priority, problem, tie};
use milp_core::space::point;
use milp_core::testing::rng;
use milp_simplex::{column, row};

// A tiny pure integer program with a tie order: small boxes, rows that a drawn point of the boxes
// meets, an objective to minimise whose few small coefficients leave many points tied, tie
// entries given as (coordinate, column, scale), and each column's branching class or none.
// Coordinates may carry several entries, appear in any order and have either sign of scale.
#[derive(Clone, Debug)]
pub struct Instance {
    boxes: Vec<(i64, i64)>,
    rows: Vec<(Vec<i64>, row::Range)>,
    objective: Vec<i64>,
    tie: Vec<(u32, usize, i64)>,
    classes: Vec<Option<priority::Class>>,
}

impl Instance {
    pub fn new(
        boxes: Vec<(i64, i64)>,
        rows: Vec<(Vec<i64>, row::Range)>,
        objective: Vec<i64>,
        tie: Vec<(u32, usize, i64)>,
        classes: Vec<Option<priority::Class>>,
    ) -> Instance {
        Instance {
            boxes,
            rows,
            objective,
            tie,
            classes,
        }
    }

    // A drawn instance puts every column in one branching class, as the tie tests always have;
    // the unclassed tests redraw the classes.
    pub fn draw(seed: u64) -> Instance {
        let mut rng = rng::Rng::new(seed, 0x71E5);
        let columns = rng.range(1, 4) as usize;
        let boxes: Vec<(i64, i64)> = (0..columns)
            .map(|_| {
                let lower = rng.range(0, 2) as i64 - 1;
                (lower, lower + rng.range(1, 2) as i64)
            })
            .collect();
        let met: Vec<i64> = boxes
            .iter()
            .map(|(lower, upper)| lower + rng.range(0, (upper - lower) as u64) as i64)
            .collect();
        let rows = (0..rng.range(0, 2))
            .map(|_| {
                let terms: Vec<i64> = (0..columns).map(|_| rng.range(0, 4) as i64 - 2).collect();
                let activity: i64 = terms.iter().zip(&met).map(|(a, x)| a * x).sum();
                let range = match rng.range(0, 2) {
                    0 => row::Range::AtMost(activity + rng.range(0, 1) as i64),
                    1 => row::Range::AtLeast(activity - rng.range(0, 1) as i64),
                    _ => row::Range::Equal(activity),
                };
                (terms, range)
            })
            .collect();
        let objective = (0..columns)
            .map(|_| match rng.range(0, 3) {
                0 => rng.range(0, 2) as i64 - 1,
                _ => 0,
            })
            .collect();
        let coordinates = rng.range(1, 3) as u32;
        let tie = (0..rng.range(1, 6))
            .map(|_| {
                (
                    rng.range(0, u64::from(coordinates) - 1) as u32,
                    rng.range(0, columns as u64 - 1) as usize,
                    rng.range(0, 6) as i64 - 3,
                )
            })
            .collect();
        let classes = vec![Some(priority::Class::new(0)); columns];

        Instance::new(boxes, rows, objective, tie, classes)
    }

    // The instance with each column's class drawn from a separate stream, none, the first or the
    // second, and now and then two more rows of positive terms, a lower and an upper limit that
    // the boxes can each meet but need not meet together, so that some instances have no point.
    pub fn reclassed(self, seed: u64) -> Instance {
        let mut rng = rng::Rng::new(seed, 0xC1A5);
        let classes = self
            .boxes
            .iter()
            .map(|_| match rng.range(0, 2) {
                0 => None,
                rank => Some(priority::Class::new(rank as u32 - 1)),
            })
            .collect();
        let extra: Vec<_> = match rng.range(0, 2) {
            0 => [row::Range::AtLeast, row::Range::AtMost]
                .into_iter()
                .map(|bound| {
                    let terms: Vec<i64> = (0..self.boxes.len())
                        .map(|_| rng.range(1, 2) as i64)
                        .collect();
                    let least: i64 = terms.iter().zip(&self.boxes).map(|(a, b)| a * b.0).sum();
                    let most: i64 = terms.iter().zip(&self.boxes).map(|(a, b)| a * b.1).sum();
                    let at = least + rng.range(0, (most - least) as u64) as i64;
                    (terms, bound(at))
                })
                .collect(),
            _ => Vec::new(),
        };

        Instance {
            rows: self.rows.into_iter().chain(extra).collect(),
            classes,
            ..self
        }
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
            built
                .row(
                    Instance::terms(terms),
                    *range,
                    core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                )
                .unwrap();
        }
        let objective = built.objective(Instance::terms(&self.objective)).unwrap();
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
        built.priorities(self.classes.clone(), None).unwrap();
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
        let inside = self
            .boxes
            .iter()
            .zip(point.values())
            .all(|((lower, upper), value)| lower <= value && value <= upper);

        inside
            && point.values().len() == self.boxes.len()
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

    pub fn value(&self, point: &point::Point) -> i128 {
        Instance::dot(&self.objective, point)
    }

    // The point's amount at every coordinate up to the last one an entry names: the sum over
    // the coordinate's entries of scale times the column's value.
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
