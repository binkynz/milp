use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level, problem};
use milp_core::space::point;
use milp_core::testing::rng;
use milp_simplex::{column, row};

// A tiny pure integer program drawn from a seed: up to five columns with small boxes, up to four
// rows, most of them met by a planted point of the boxes, now and then an indicator record from a
// binary column to another column whose box reaches above zero, with the row that states it
// after the drawn rows, and an objective to minimise.
#[derive(Clone, Debug)]
pub struct Instance {
    boxes: Vec<(i64, i64)>,
    rows: Vec<(Vec<i64>, row::Range)>,
    indicators: Vec<(usize, usize)>,
    objective: Vec<i64>,
}

impl Instance {
    pub fn draw(seed: u64) -> Instance {
        let mut rng = rng::Rng::new(seed, 0xC0DE);
        let columns = rng.range(1, 5) as usize;
        let boxes: Vec<(i64, i64)> = (0..columns)
            .map(|_| {
                let lower = rng.range(0, 1) as i64 - 1;
                (lower, lower + rng.range(1, 3) as i64)
            })
            .collect();
        let planted: Vec<i64> = boxes
            .iter()
            .map(|(lower, upper)| lower + rng.range(0, (upper - lower) as u64) as i64)
            .collect();
        let rows = (0..rng.range(0, 4))
            .map(|_| {
                let mut terms: Vec<i64> =
                    (0..columns).map(|_| rng.range(0, 6) as i64 - 3).collect();
                if terms.iter().all(|a| *a == 0) {
                    *terms.first_mut().unwrap() = 1;
                }
                let activity: i64 = terms.iter().zip(&planted).map(|(a, x)| a * x).sum();
                // One row in eight is drawn off the planted point, so some instances have none.
                let off = match rng.range(0, 7) {
                    0 => rng.range(1, 3) as i64,
                    _ => 0,
                };
                let slack = rng.range(0, 2) as i64;
                let range = match rng.range(0, 3) {
                    0 => row::Range::AtMost(activity + slack - off),
                    1 => row::Range::AtLeast(activity - slack + off),
                    2 if slack > 0 => {
                        row::Range::between(activity - slack + off, activity + slack + off).unwrap()
                    }
                    _ => row::Range::Equal(activity + off),
                };
                // A range out of reach of the boxes, which the builder refuses, is drawn at the
                // planted point instead.
                let (least, most) = terms.iter().zip(&boxes).fold(
                    (0_i64, 0_i64),
                    |(least, most), (a, (lower, upper))| match *a > 0 {
                        true => (least + a * lower, most + a * upper),
                        false => (least + a * upper, most + a * lower),
                    },
                );
                let reached = match range {
                    row::Range::AtMost(upper) => least <= upper,
                    row::Range::AtLeast(lower) => most >= lower,
                    row::Range::Equal(value) => least <= value && value <= most,
                    row::Range::Between(between) => {
                        least <= between.upper() && between.lower() <= most
                    }
                };
                let range = match reached {
                    true => range,
                    false => row::Range::Equal(activity),
                };
                (terms, range)
            })
            .collect();
        let binaries: Vec<usize> = (0..columns)
            .filter(|slot| boxes.get(*slot) == Some(&(0, 1)))
            .collect();
        let indicators = match (binaries.first(), rng.range(0, 2)) {
            (Some(literal), 0) if columns > 1 => {
                let forced = (*literal + 1 + rng.range(0, columns as u64 - 2) as usize) % columns;
                // A record's row needs a column that can be positive; one that cannot is held
                // at zero or below by its box already.
                match boxes.get(forced).is_some_and(|(_, upper)| *upper > 0) {
                    true => vec![(*literal, forced)],
                    false => Vec::new(),
                }
            }
            _ => Vec::new(),
        };
        let objective = (0..columns).map(|_| rng.range(0, 10) as i64 - 5).collect();

        Instance {
            boxes,
            rows,
            indicators,
            objective,
        }
    }

    pub fn problem(&self) -> problem::MipProblem {
        let mut built = self.built();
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

        built.build()
    }

    // The boxes, rows and indicator records, with no level yet.
    pub fn built(&self) -> builder::Builder {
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
        for (slot, (literal, forced)) in self.indicators.iter().enumerate() {
            let upper = self.boxes.get(*forced).unwrap().1;
            let (literal, forced) = (
                core_column::Id::new(*literal as u32),
                core_column::Id::new(*forced as u32),
            );
            let row = built
                .row(
                    vec![(forced, 1), (literal, upper)],
                    row::Range::AtMost(upper),
                    core_row::Origin::Model(core_row::Tag::new((self.rows.len() + slot) as u32)),
                )
                .unwrap();
            built.indicator(literal, forced, row).unwrap();
        }

        built
    }

    // Every point of the boxes.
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

    // The point meets every box, row and indicator record.
    pub fn meets(&self, point: &point::Point) -> bool {
        let values = point.values();
        let inside = values.len() == self.boxes.len()
            && self
                .boxes
                .iter()
                .zip(values)
                .all(|((lower, upper), value)| lower <= value && value <= upper);
        let rows = self.rows.iter().all(|(terms, range)| {
            let activity: i128 = terms
                .iter()
                .zip(values)
                .map(|(a, x)| i128::from(*a) * i128::from(*x))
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
        });
        let records = self.indicators.iter().all(|(literal, forced)| {
            values.get(*literal).is_none_or(|value| *value < 1)
                || values.get(*forced).is_some_and(|value| *value <= 0)
        });

        inside && rows && records
    }

    fn terms(dense: &[i64]) -> Vec<(core_column::Id, i64)> {
        dense
            .iter()
            .enumerate()
            .filter(|(_, value)| **value != 0)
            .map(|(slot, value)| (core_column::Id::new(slot as u32), *value))
            .collect()
    }
}
