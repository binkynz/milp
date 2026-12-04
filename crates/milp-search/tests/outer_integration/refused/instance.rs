use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level, priority, problem};
use milp_core::space::point;
use milp_core::testing::rng;
use milp_simplex::{column, row};

// A tiny pure integer program drawn from a seed: up to four columns with small boxes, up to
// three rows that a drawn point of the boxes meets, so the rows leave some point, and an
// objective to minimise. A drawn instance puts every column in one branching class.
#[derive(Clone, Debug)]
pub struct Instance {
    boxes: Vec<(i64, i64)>,
    rows: Vec<(Vec<i64>, row::Range)>,
    objective: Vec<i64>,
    classes: Vec<Option<priority::Class>>,
}

impl Instance {
    pub fn new(
        boxes: Vec<(i64, i64)>,
        rows: Vec<(Vec<i64>, row::Range)>,
        objective: Vec<i64>,
        classes: Vec<Option<priority::Class>>,
    ) -> Instance {
        Instance {
            boxes,
            rows,
            objective,
            classes,
        }
    }

    // The instance a problem of this shape was built from: every column integer, rows over
    // the model's tags in order, one objective at one level.
    #[cfg(feature = "serde")]
    pub fn of(problem: &problem::MipProblem) -> Instance {
        let columns = problem.columns().len();
        let dense = |terms: &[(core_column::Id, i64)]| {
            let mut values = vec![0; columns];
            for (column, value) in terms {
                *values.get_mut(column.slot()).unwrap() = *value;
            }
            values
        };

        Instance::new(
            problem
                .columns()
                .iter()
                .map(|(_, column)| (column.bounds().lower(), column.bounds().upper()))
                .collect(),
            problem
                .rows()
                .iter()
                .map(|(_, row)| (dense(row.terms()), row.range()))
                .collect(),
            dense(problem.objectives().objectives().first().unwrap().terms()),
            (0..columns)
                .map(|slot| {
                    problem
                        .priorities()
                        .class(core_column::Id::new(slot as u32))
                })
                .collect(),
        )
    }

    pub fn draw(seed: u64) -> Instance {
        let mut rng = rng::Rng::new(seed, 0x5EED);
        let columns = rng.range(1, 4) as usize;
        let boxes: Vec<(i64, i64)> = (0..columns)
            .map(|_| {
                let lower = rng.range(0, 1) as i64 - 1;
                (lower, lower + rng.range(1, 3) as i64)
            })
            .collect();
        let met: Vec<i64> = boxes
            .iter()
            .map(|(lower, upper)| lower + rng.range(0, (upper - lower) as u64) as i64)
            .collect();
        let rows = (0..rng.range(0, 3))
            .map(|_| {
                let terms: Vec<i64> = (0..columns).map(|_| rng.range(0, 6) as i64 - 3).collect();
                let activity: i64 = terms.iter().zip(&met).map(|(a, x)| a * x).sum();
                let slack = rng.range(0, 2) as i64;
                let range = match rng.range(0, 2) {
                    0 => row::Range::AtMost(activity + slack),
                    1 => row::Range::AtLeast(activity - slack),
                    _ => row::Range::Equal(activity),
                };
                (terms, range)
            })
            .collect();
        let objective = (0..columns).map(|_| rng.range(0, 10) as i64 - 5).collect();
        let classes = vec![Some(priority::Class::new(0)); columns];

        Instance::new(boxes, rows, objective, classes)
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
                let activity = terms
                    .iter()
                    .zip(point.values())
                    .map(|(a, x)| i128::from(*a) * i128::from(*x))
                    .sum::<i128>();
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

    fn terms(values: &[i64]) -> Vec<(core_column::Id, i64)> {
        values
            .iter()
            .enumerate()
            .filter(|(_, value)| **value != 0)
            .map(|(slot, value)| (core_column::Id::new(slot as u32), *value))
            .collect()
    }
}
