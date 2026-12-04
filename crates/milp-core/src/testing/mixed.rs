//! Draw tiny mixed programs of one to three levels, with general integers, continuous columns gated by big-M rows and a point they meet, so the search's bookkeeping is tested against enumeration on programs of every shape it meets.

use milp_simplex::{bound, column as engine_column, row as engine_row};

use crate::model::{builder, column, level, problem, row};
use crate::space::point;
use crate::testing::rng;

// A mixed program: integer columns in small boxes, then continuous columns, each at most its cap
// times an integer column, `x − cap·y ≤ 0`, and asked for together with integer columns,
// `x + Σ a·y ≥ q`, so every continuous column sits in two rows with a coefficient of one and a
// completion of an integer point is integral whenever one exists; integer rows a drawn point
// meets; and one to three levels over the integer columns, each on the grid of its costs' common
// divisor and each but the last held by a row of its own. Each column, row and objective lists its coefficients by column slot.
// `indicated` adds indicator records, each (literal, forced, row) by slot: a binary column that at
// one holds another column at zero, with the row `x + U·b ≤ U` that states it, the last of the
// rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mixed {
    pub integers: Vec<(i64, i64)>,
    pub continuous: Vec<(i64, i64)>,
    pub rows: Vec<(Vec<i64>, engine_row::Range)>,
    pub objectives: Vec<Vec<i64>>,
    pub indicators: Vec<(usize, usize, usize)>,
}

impl Mixed {
    pub fn draw(seed: u64) -> Mixed {
        let mut rng = rng::Rng::new(seed, 0x317E);
        let integers: Vec<(i64, i64)> = (0..rng.range(2, 4))
            .map(|_| (0, rng.range(1, 3) as i64))
            .collect();
        let continuous: Vec<(i64, i64)> = (0..rng.range(0, 2))
            .map(|_| (0, rng.range(2, 4) as i64))
            .collect();
        let width = integers.len() + continuous.len();
        let met: Vec<i64> = integers
            .iter()
            .map(|(lower, upper)| lower + rng.range(0, (upper - lower) as u64) as i64)
            .collect();
        let mut rows: Vec<(Vec<i64>, engine_row::Range)> = (0..rng.range(1, 3))
            .map(|_| {
                let terms: Vec<i64> = (0..width)
                    .map(|slot| match slot < integers.len() {
                        true => rng.range(0, 4) as i64 - 1,
                        false => 0,
                    })
                    .collect();
                let activity: i64 = terms.iter().zip(&met).map(|(a, x)| a * x).sum();
                let range = match rng.range(0, 2) {
                    0 => engine_row::Range::AtMost(activity + rng.range(0, 1) as i64),
                    1 => engine_row::Range::AtLeast(activity - rng.range(0, 1) as i64),
                    _ => engine_row::Range::Equal(activity),
                };
                (terms, range)
            })
            .collect();
        for (slot, (_, cap)) in continuous.iter().enumerate() {
            let column = integers.len() + slot;
            let gate = rng.range(0, integers.len() as u64 - 1) as usize;
            let value = rng.range(
                0,
                (*cap * met.get(gate).copied().unwrap_or(0)).min(*cap) as u64,
            ) as i64;
            let gating: Vec<i64> = (0..width)
                .map(|place| match place {
                    _ if place == column => 1,
                    _ if place == gate => -cap,
                    _ => 0,
                })
                .collect();
            rows.push((gating, engine_row::Range::AtMost(0)));
            let helper = rng.range(0, integers.len() as u64 - 1) as usize;
            let asking: Vec<i64> = (0..width)
                .map(|place| match place {
                    _ if place == column => 1,
                    _ if place == helper => 1,
                    _ => 0,
                })
                .collect();
            let asked = value + met.get(helper).copied().unwrap_or(0) - rng.range(0, 1) as i64;
            rows.push((asking, engine_row::Range::AtLeast(asked)));
        }
        let objectives = (0..rng.range(1, 3))
            .map(|_| {
                let mut terms: Vec<i64> = (0..width)
                    .map(|slot| match slot < integers.len() {
                        true => [0, 1, 2, -1]
                            .get(rng.range(0, 3) as usize)
                            .copied()
                            .unwrap_or(0),
                        false => 0,
                    })
                    .collect();
                if terms.iter().all(|value| *value == 0)
                    && let Some(first) = terms.first_mut()
                {
                    *first = 1;
                }
                terms
            })
            .collect();

        Mixed {
            integers,
            continuous,
            rows,
            objectives,
            indicators: Vec::new(),
        }
    }

    // The seed's program with one or two indicator records where it has a binary column: each
    // from a binary to another column, integer or continuous, with its row after the drawn rows
    // and U the forced column's upper bound or one more.
    pub fn indicated(seed: u64) -> Mixed {
        let drawn = Mixed::draw(seed);
        let mut rng = rng::Rng::new(seed, 0x1D1C);
        let uppers: Vec<i64> = drawn
            .integers
            .iter()
            .chain(&drawn.continuous)
            .map(|(_, upper)| *upper)
            .collect();
        let binaries: Vec<usize> = (0..drawn.integers.len())
            .filter(|slot| drawn.integers.get(*slot) == Some(&(0, 1)))
            .collect();
        let mut rows = drawn.rows.clone();
        let mut indicators = Vec::new();
        for _ in 0..rng.range(1, 2) {
            let literal = binaries
                .get(rng.range(0, binaries.len().max(1) as u64 - 1) as usize)
                .copied();
            let forced = rng.range(0, uppers.len() as u64 - 1) as usize;
            let slack = rng.range(0, 1) as i64;
            let (Some(literal), Some(upper)) = (literal, uppers.get(forced)) else {
                continue;
            };
            if literal == forced {
                continue;
            }
            let terms: Vec<i64> = (0..uppers.len())
                .map(|place| match place {
                    _ if place == forced => 1,
                    _ if place == literal => upper + slack,
                    _ => 0,
                })
                .collect();
            indicators.push((literal, forced, rows.len()));
            rows.push((terms, engine_row::Range::AtMost(upper + slack)));
        }

        Mixed {
            rows,
            indicators,
            ..drawn
        }
    }

    // The program without its records and their rows.
    pub fn bare(&self) -> Mixed {
        Mixed {
            rows: self
                .rows
                .iter()
                .take(self.rows.len().saturating_sub(self.indicators.len()))
                .cloned()
                .collect(),
            indicators: Vec::new(),
            ..self.clone()
        }
    }

    // Whether a point of every column keeps every record's rule, read with no row: the literal
    // below one or the forced column at zero or below.
    pub fn ruled(&self, point: &point::Point) -> bool {
        let value = |slot: usize| point.values().get(slot).copied().unwrap_or(0);

        self.indicators
            .iter()
            .all(|(literal, forced, _)| value(*literal) < 1 || value(*forced) <= 0)
    }

    pub fn problem(&self) -> Option<problem::MipProblem> {
        self.shifted(&[])
    }

    // The problem with each earlier level held by the rule given for it, exactly where none is.
    pub fn loosened(&self, rules: &[level::Rule]) -> Option<problem::MipProblem> {
        self.built(&[], &[], rules)
    }

    // The problem with each level's value its costs plus the constant given for it, none where
    // none is given.
    pub fn shifted(&self, constants: &[i128]) -> Option<problem::MipProblem> {
        self.built(constants, &[], &[])
    }

    // The problem with each side named, by column slot, left free and stated instead by a row
    // of its own after the program's rows, `x ≥ l` or `x ≤ u`: the same points, with free sides
    // for the methods to read.
    pub fn freed(&self, free: &[(usize, bound::Side)]) -> Option<problem::MipProblem> {
        self.built(&[], free, &[])
    }

    // Every assignment of the integer columns, in lexicographic order.
    pub fn assignments(&self) -> Vec<Vec<i64>> {
        self.integers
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
    }

    // Whether a point of every column meets the boxes and rows.
    pub fn meets(&self, point: &point::Point) -> bool {
        let boxes = self.integers.iter().chain(&self.continuous);

        point.values().len() == self.integers.len() + self.continuous.len()
            && boxes
                .zip(point.values())
                .all(|((lower, upper), value)| lower <= value && value <= upper)
            && self.rows.iter().all(|(terms, range)| {
                let activity = Mixed::dot(terms, point.values());
                match range {
                    engine_row::Range::AtMost(upper) => activity <= i128::from(*upper),
                    engine_row::Range::AtLeast(lower) => activity >= i128::from(*lower),
                    engine_row::Range::Equal(value) => activity == i128::from(*value),
                    engine_row::Range::Between(between) => {
                        i128::from(between.lower()) <= activity
                            && activity <= i128::from(between.upper())
                    }
                }
            })
    }

    // A point's value at each level, from its integer columns.
    pub fn values(&self, integers: &[i64]) -> Vec<i128> {
        self.objectives
            .iter()
            .map(|terms| Mixed::dot(terms, integers))
            .collect()
    }

    fn built(
        &self,
        constants: &[i128],
        free: &[(usize, bound::Side)],
        rules: &[level::Rule],
    ) -> Option<problem::MipProblem> {
        let mut built = builder::Builder::new();
        let columns: Vec<((i64, i64), column::Integrality)> = self
            .integers
            .iter()
            .map(|boxed| (*boxed, column::Integrality::Integer))
            .chain(
                self.continuous
                    .iter()
                    .map(|boxed| (*boxed, column::Integrality::Continuous)),
            )
            .collect();
        let freed = |slot: usize, side: bound::Side| free.contains(&(slot, side));
        for (slot, ((lower, upper), integrality)) in columns.iter().enumerate() {
            let sided = |side: bound::Side, value: i64| match freed(slot, side) {
                true => column::Side::Free,
                false => column::Side::Finite(value),
            };
            built
                .sided(
                    column::Column::sided(
                        sided(bound::Side::Lower, *lower),
                        sided(bound::Side::Upper, *upper),
                        *integrality,
                    )
                    .ok()?,
                )
                .ok()?;
        }
        let mut ids: Vec<Option<row::Id>> = Vec::with_capacity(self.rows.len());
        for (slot, (terms, range)) in self.rows.iter().enumerate() {
            let terms = Mixed::terms(terms);
            if terms.is_empty() {
                ids.push(None);
                continue;
            }
            ids.push(Some(
                built
                    .row(
                        terms,
                        *range,
                        row::Origin::Model(row::Tag::new(slot as u32)),
                    )
                    .ok()?,
            ));
        }
        for (slot, side) in free {
            let ((lower, upper), _) = columns.get(*slot)?;
            let range = match side {
                bound::Side::Lower => engine_row::Range::AtLeast(*lower),
                bound::Side::Upper => engine_row::Range::AtMost(*upper),
            };
            built
                .row(
                    vec![(column::Id::new(u32::try_from(*slot).ok()?), 1)],
                    range,
                    row::Origin::Model(row::Tag::new(u32::try_from(self.rows.len()).ok()?)),
                )
                .ok()?;
        }
        for (literal, forced, row) in &self.indicators {
            built
                .indicator(
                    column::Id::new(*literal as u32),
                    column::Id::new(*forced as u32),
                    ids.get(*row).copied().flatten()?,
                )
                .ok()?;
        }
        let last = self.objectives.len().saturating_sub(1);
        for (place, terms) in self.objectives.iter().enumerate() {
            let objective = built.objective(Mixed::terms(terms)).ok()?;
            let id = level::Id::new(place as u32);
            let (held, position) = match place == last {
                true => (None, level::Position::Last),
                false => (
                    Some(
                        built
                            .row(
                                Mixed::terms(terms),
                                engine_row::Range::AtMost(engine_column::Bounds::LIMIT),
                                row::Origin::Level(id),
                            )
                            .ok()?,
                    ),
                    level::Position::Earlier,
                ),
            };
            let grid = terms
                .iter()
                .fold(0_i64, |grid, cost| Mixed::divisor(grid, cost.abs()));
            built
                .level(level::Level::new(
                    objective,
                    constants.get(place).copied().unwrap_or(0),
                    Some(i128::from(grid.max(1))),
                    match place == last {
                        true => level::Rule::Exact,
                        false => rules.get(place).copied().unwrap_or(level::Rule::Exact),
                    },
                    held,
                    position,
                ))
                .ok()?;
        }

        Some(built.build())
    }

    fn divisor(first: i64, second: i64) -> i64 {
        match second {
            0 => first,
            _ => Mixed::divisor(second, first % second),
        }
    }

    fn dot(values: &[i64], point: &[i64]) -> i128 {
        values
            .iter()
            .zip(point)
            .map(|(c, x)| i128::from(*c) * i128::from(*x))
            .sum()
    }

    fn terms(values: &[i64]) -> Vec<(column::Id, i64)> {
        values
            .iter()
            .enumerate()
            .filter(|(_, value)| **value != 0)
            .map(|(slot, value)| (column::Id::new(slot as u32), *value))
            .collect()
    }
}
