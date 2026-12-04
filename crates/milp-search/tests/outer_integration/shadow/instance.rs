use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level, priority, problem};
use milp_core::space::point;
use milp_core::testing::rng;
use milp_simplex::{column, row};

// A small pure integer program whose LP optimum is often fractional: boxes of up to four values,
// two to four rows a drawn point meets, of mixed-sign coefficients up to nine, some covering rows
// of positive terms, and an objective of mixed signs to minimise. Small enough that every point
// of the boxes can be tried.
#[derive(Clone, Debug)]
pub struct Instance {
    boxes: Vec<(i64, i64)>,
    rows: Vec<(Vec<i64>, row::Range)>,
    objective: Vec<i64>,
}

impl Instance {
    pub fn draw(seed: u64) -> Instance {
        let mut rng = rng::Rng::new(seed, 0x6A3E);
        let columns = rng.range(6, 9) as usize;
        let boxes: Vec<(i64, i64)> = (0..columns)
            .map(|_| (0, 1 + rng.range(0, 1) as i64))
            .collect();
        let met: Vec<i64> = boxes
            .iter()
            .map(|(lower, upper)| lower + rng.range(0, (upper - lower) as u64) as i64)
            .collect();
        let rows = (0..rng.range(3, 6))
            .map(|_| {
                let covering = rng.range(0, 2) == 0;
                let terms: Vec<i64> = (0..columns)
                    .map(|_| match covering {
                        true => rng.range(0, 4) as i64,
                        false => rng.range(0, 18) as i64 - 9,
                    })
                    .collect();
                let activity: i64 = terms.iter().zip(&met).map(|(a, x)| a * x).sum();
                let range = match covering {
                    true => row::Range::AtLeast(activity - rng.range(0, 1) as i64),
                    false => row::Range::AtMost(activity + rng.range(0, 2) as i64),
                };
                (terms, range)
            })
            .collect();
        let objective = (0..columns).map(|_| rng.range(0, 14) as i64 - 6).collect();

        Instance {
            boxes,
            rows,
            objective,
        }
    }

    pub fn rows(&self) -> usize {
        self.rows.len()
    }

    pub fn columns(&self) -> usize {
        self.boxes.len()
    }

    pub fn problem(&self) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        self.columns_into(&mut built);
        self.rows_into(&mut built);
        let objective = built.objective(self.objective_terms()).unwrap();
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

    // The boxes, as integer columns in order.
    pub fn columns_into(&self, built: &mut builder::Builder) {
        for (lower, upper) in &self.boxes {
            built
                .column(
                    column::Bounds::new(*lower, *upper).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
        }
    }

    // The drawn rows, as problem rows in order from the first.
    pub fn rows_into(&self, built: &mut builder::Builder) {
        for (slot, (terms, range)) in self.rows.iter().enumerate() {
            built
                .row(
                    Instance::terms(terms),
                    *range,
                    core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                )
                .unwrap();
        }
    }

    pub fn objective_terms(&self) -> Vec<(core_column::Id, i64)> {
        Instance::terms(&self.objective)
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
