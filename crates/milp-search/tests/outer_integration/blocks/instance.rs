use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level, problem, tie};
use milp_core::testing::rng;
use milp_simplex::{column, row};

// A small lexicographic covering program: two demand rows, each met by two sources' integer
// amounts and a shortfall amount, `Σ x + u = q`; each source gated on one of two binaries,
// `x − cap·g ≤ 0`; now and then a floor column over each demand, `z − Σ h·x ≥ 0`, a total
// column, `t − Σ s·x = 0`, an extra row across demands, and an indicator record from a binary
// to a shortfall with the row that states it. Two or three levels drawn from a sum of costs with the shortfalls dear, the
// count of binaries open, the floor, and the total maximised; each level but the last held by
// a row; at the last level a tie coordinate per source, now and then one over two sources.
// Small enough to enumerate every point.
#[derive(Clone, Debug)]
pub struct Instance {
    pub boxes: Vec<(i64, i64)>,
    pub rows: Vec<(Vec<(usize, i64)>, row::Range)>,
    pub levels: Vec<Vec<(usize, i64)>>,
    pub ties: Vec<(u32, usize, i64)>,
    pub records: Vec<(usize, usize)>,
}

// What a level minimises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Aim {
    Cost,
    Distinct,
    Floor,
    Share,
}

impl Instance {
    pub fn draw(seed: u64) -> Instance {
        let mut rng = rng::Rng::new(seed, 0xB10C);
        let mut boxes: Vec<(i64, i64)> = Vec::new();
        let lines: Vec<usize> = (0..4)
            .map(|_| {
                boxes.push((0, rng.range(1, 2) as i64));
                boxes.len() - 1
            })
            .collect();
        let demands: Vec<i64> = (0..2).map(|_| rng.range(1, 2) as i64).collect();
        let uncovered: Vec<usize> = demands
            .iter()
            .map(|demand| {
                boxes.push((0, *demand));
                boxes.len() - 1
            })
            .collect();
        let groups: Vec<usize> = (0..2)
            .map(|_| {
                boxes.push((0, 1));
                boxes.len() - 1
            })
            .collect();
        let floor = boxes.len();
        boxes.push((0, 6));
        let share = boxes.len();
        boxes.push((0, 8));
        let mut rows: Vec<(Vec<(usize, i64)>, row::Range)> = Vec::new();
        for item in 0..2 {
            let (one, two) = (
                *lines.get(2 * item).unwrap(),
                *lines.get(2 * item + 1).unwrap(),
            );
            rows.push((
                vec![(one, 1), (two, 1), (*uncovered.get(item).unwrap(), 1)],
                row::Range::Equal(*demands.get(item).unwrap()),
            ));
        }
        for line in &lines {
            let group = *groups.get(rng.range(0, 1) as usize).unwrap();
            rows.push((
                vec![(*line, 1), (group, -boxes.get(*line).unwrap().1)],
                row::Range::AtMost(0),
            ));
        }
        let floored = rng.range(0, 1) == 1;
        if floored {
            for item in 0..2 {
                let mut terms = vec![(floor, 1)];
                for line in [
                    *lines.get(2 * item).unwrap(),
                    *lines.get(2 * item + 1).unwrap(),
                ] {
                    let h = rng.range(0, 3) as i64;
                    if h > 0 {
                        terms.push((line, -h));
                    }
                }
                terms.sort();
                rows.push((terms, row::Range::AtLeast(0)));
            }
        }
        let shared = rng.range(0, 1) == 1;
        if shared {
            let mut terms = vec![(share, 1)];
            for line in &lines {
                let s = rng.range(0, 2) as i64;
                if s > 0 {
                    terms.push((*line, -s));
                }
            }
            terms.sort();
            rows.push((terms, row::Range::Equal(0)));
        }
        if rng.range(0, 2) == 0 {
            rows.push((
                vec![(*lines.get(1).unwrap(), 1), (*lines.get(2).unwrap(), 1)],
                row::Range::AtMost(rng.range(1, 2) as i64),
            ));
        }
        let records = match rng.range(0, 2) {
            0 => vec![(*groups.first().unwrap(), *uncovered.first().unwrap())],
            _ => Vec::new(),
        };
        let mut pool = vec![Aim::Cost, Aim::Distinct];
        if floored {
            pool.push(Aim::Floor);
        }
        if shared {
            pool.push(Aim::Share);
        }
        let pool = rng.shuffle(pool);
        let count = (rng.range(2, 3) as usize).min(pool.len());
        let levels = pool
            .iter()
            .take(count)
            .map(|aim| match aim {
                Aim::Cost => lines
                    .iter()
                    .map(|line| (*line, rng.range(0, 4) as i64))
                    .chain(uncovered.iter().map(|column| (*column, 5)))
                    .filter(|(_, c)| *c != 0)
                    .collect(),
                Aim::Distinct => groups.iter().map(|group| (*group, 1)).collect(),
                Aim::Floor => vec![(floor, 1)],
                Aim::Share => vec![(share, -1)],
            })
            .collect();
        let ties = lines
            .iter()
            .enumerate()
            .map(|(at, line)| {
                let coordinate = match (at, rng.range(0, 3)) {
                    (3, 0) => 2,
                    _ => at as u32,
                };
                let scale = match rng.range(0, 3) {
                    0 => -1,
                    _ => 1,
                };
                (coordinate, *line, scale)
            })
            .collect();

        Instance {
            boxes,
            rows,
            levels,
            ties,
            records,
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
        let terms = |listed: &[(usize, i64)]| -> Vec<(core_column::Id, i64)> {
            listed
                .iter()
                .map(|(column, a)| (core_column::Id::new(*column as u32), *a))
                .collect()
        };
        for (slot, (listed, range)) in self.rows.iter().enumerate() {
            built
                .row(
                    terms(listed),
                    *range,
                    core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                )
                .unwrap();
        }
        let last = self.levels.len() - 1;
        for (at, listed) in self.levels.iter().enumerate() {
            let objective = built.objective(terms(listed)).unwrap();
            let (row, position) = match at == last {
                true => (None, level::Position::Last),
                false => (
                    Some(
                        built
                            .row(
                                terms(listed),
                                row::Range::AtMost(column::Bounds::LIMIT),
                                core_row::Origin::Level(level::Id::new(at as u32)),
                            )
                            .unwrap(),
                    ),
                    level::Position::Earlier,
                ),
            };
            built
                .level(level::Level::new(
                    objective,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    row,
                    position,
                ))
                .unwrap();
        }
        for (coordinate, column, scale) in &self.ties {
            built
                .tie(tie::Entry::new(
                    tie::Coordinate::new(*coordinate),
                    core_column::Id::new(*column as u32),
                    *scale,
                ))
                .unwrap();
        }
        // Each record's row after every other row, so no row's id moves with a record.
        for (slot, (literal, forced)) in self.records.iter().enumerate() {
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

        built.build()
    }

    // Every box, row and indicator record holds.
    pub fn meets(&self, values: &[i64]) -> bool {
        let inside = values.len() == self.boxes.len()
            && self
                .boxes
                .iter()
                .zip(values)
                .all(|((lower, upper), value)| lower <= value && value <= upper);
        let rows = self.rows.iter().all(|(terms, range)| {
            let activity: i128 = terms
                .iter()
                .map(|(column, a)| i128::from(*a) * i128::from(*values.get(*column).unwrap()))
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
        let records = self.records.iter().all(|(literal, forced)| {
            *values.get(*literal).unwrap() < 1 || *values.get(*forced).unwrap() == 0
        });

        inside && rows && records
    }

    pub fn value(&self, level: usize, values: &[i64]) -> i128 {
        self.levels
            .get(level)
            .unwrap()
            .iter()
            .map(|(column, c)| i128::from(*c) * i128::from(*values.get(*column).unwrap()))
            .sum()
    }

    // The amount at each tie coordinate, in coordinate order.
    pub fn amounts(&self, values: &[i64]) -> Vec<i64> {
        let top = self.ties.iter().map(|(c, _, _)| *c).max().unwrap_or(0);
        (0..=top)
            .map(|coordinate| {
                self.ties
                    .iter()
                    .filter(|(c, _, _)| *c == coordinate)
                    .map(|(_, column, scale)| scale * *values.get(*column).unwrap())
                    .sum()
            })
            .collect()
    }

    // Every point of the boxes.
    pub fn points(&self) -> Vec<Vec<i64>> {
        self.boxes
            .iter()
            .fold(vec![Vec::new()], |points, (lower, upper)| {
                points
                    .into_iter()
                    .flat_map(|point| {
                        (*lower..=*upper).map(move |value| {
                            let mut next = point.clone();
                            next.push(value);
                            next
                        })
                    })
                    .collect()
            })
    }
}
