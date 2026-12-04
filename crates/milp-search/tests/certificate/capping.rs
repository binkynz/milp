use milp_core::model::row as core_row;
use milp_core::model::{builder, column, level, problem};
use milp_core::testing::rng;
use milp_simplex::{column as engine_column, row};

// A boxed program of two or three levels whose holds cap columns through every reading the
// engine makes of a held level: integer columns in small boxes, a point they meet, integer rows
// on either side and as equations, one row `y_b − y_a ≥ d` that caps y_a from its lower side, and
// often an equation `e·z + Σ a_j y_j = b` (e = ±1) whose one continuous column z takes only whole
// values. Earlier levels cost integer columns at one to three, each held by a row of its own or
// by its line alone. A wide draw adds continuous columns x0, x1 in [0, 10000] with `x1 − x0 ≤ 1`,
// x0 costed at one on the first level, so a hold just below its reach caps a side above a
// thousand by less than a thousandth of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capping {
    pub columns: Vec<((i64, i64), column::Integrality)>,
    pub rows: Vec<(Vec<(usize, i64)>, row::Range)>,
    pub levels: Vec<(Vec<(usize, i64)>, Held)>,
}

// How an earlier level is held: by a row of its own, or by its line alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Held {
    Row,
    Line,
}

// Whether a draw adds the wide continuous columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    Small,
    Wide,
}

impl Capping {
    pub const WIDE: i64 = 10_000;

    pub fn draw(seed: u64, width: Width, held: &[Held]) -> Capping {
        let mut rng = rng::Rng::new(seed, 0xCA99);
        let count = rng.range(3, 5) as usize;
        let integers: Vec<(i64, i64)> = (0..count)
            .map(|_| {
                let lower = rng.range(0, 1) as i64;
                (lower, lower + rng.range(1, 3) as i64)
            })
            .collect();
        let met: Vec<i64> = integers
            .iter()
            .map(|(lower, upper)| lower + rng.range(0, (upper - lower) as u64) as i64)
            .collect();
        let mut columns: Vec<((i64, i64), column::Integrality)> = integers
            .iter()
            .map(|boxed| (*boxed, column::Integrality::Integer))
            .collect();
        let activity = |terms: &[(usize, i64)]| -> i64 {
            terms
                .iter()
                .map(|(slot, a)| a * met.get(*slot).copied().unwrap_or(0))
                .sum()
        };
        let pick = |rng: &mut rng::Rng| rng.range(0, count as u64 - 1) as usize;
        let mut rows = Vec::new();
        for _ in 0..rng.range(1, 3) {
            let terms: Vec<(usize, i64)> = (0..count)
                .map(|slot| (slot, rng.range(0, 4) as i64 - 2))
                .filter(|(_, a)| *a != 0)
                .collect();
            if terms.is_empty() {
                continue;
            }
            let at = activity(&terms);
            let range = match rng.range(0, 2) {
                0 => row::Range::AtMost(at + rng.range(0, 1) as i64),
                1 => row::Range::AtLeast(at - rng.range(0, 1) as i64),
                _ => row::Range::Equal(at),
            };
            rows.push((terms, range));
        }
        let (a, b) = (pick(&mut rng), pick(&mut rng));
        if a != b {
            let terms = vec![(b, 1), (a, -1)];
            let at = activity(&terms) - rng.range(0, 1) as i64;
            rows.push((terms, row::Range::AtLeast(at)));
        }
        if rng.range(0, 2) > 0 {
            let z = columns.len();
            columns.push(((0, 8), column::Integrality::Continuous));
            let e = match rng.range(0, 1) {
                0 => 1,
                _ => -1,
            };
            let (first, second) = (pick(&mut rng), pick(&mut rng));
            let mut terms = vec![(z, e), (first, Capping::entry(&mut rng))];
            if second != first {
                terms.push((second, Capping::entry(&mut rng)));
            }
            let value = e * rng.range(0, 4) as i64 + activity(&terms);
            rows.push((terms, row::Range::Equal(value)));
        }
        let wide = match width {
            Width::Small => None,
            Width::Wide => {
                let x0 = columns.len();
                columns.push(((0, Capping::WIDE), column::Integrality::Continuous));
                columns.push(((0, Capping::WIDE), column::Integrality::Continuous));
                rows.push((vec![(x0 + 1, 1), (x0, -1)], row::Range::AtMost(1)));
                Some(x0)
            }
        };
        let count_levels = rng.range(2, 3) as usize;
        let levels = (0..count_levels)
            .map(|place| {
                let mut terms: Vec<(usize, i64)> = (0..count)
                    .map(|slot| (slot, rng.range(0, 3) as i64))
                    .filter(|(_, cost)| *cost != 0)
                    .collect();
                if terms.is_empty() {
                    terms.push((pick(&mut rng), 1));
                }
                if let (0, Some(x0)) = (place, wide) {
                    terms.push((x0, 1));
                }
                let kept = held
                    .get(rng.range(0, held.len().max(1) as u64 - 1) as usize)
                    .copied()
                    .unwrap_or(Held::Row);
                (terms, kept)
            })
            .collect();

        Capping {
            columns,
            rows,
            levels,
        }
    }

    // An equation's entry on an integer column: one, two or minus one.
    fn entry(rng: &mut rng::Rng) -> i64 {
        match rng.range(0, 2) {
            0 => 1,
            1 => 2,
            _ => -1,
        }
    }

    // A level's least value over the boxes.
    pub fn least(&self, level: usize) -> i128 {
        self.levels.get(level).map_or(0, |(terms, _)| {
            terms
                .iter()
                .filter_map(|(slot, cost)| {
                    let ((lower, upper), _) = self.columns.get(*slot)?;
                    Some(i128::from(*cost) * i128::from(if *cost > 0 { *lower } else { *upper }))
                })
                .sum()
        })
    }

    pub fn problem(&self) -> Option<problem::MipProblem> {
        let mut built = builder::Builder::new();
        for ((lower, upper), integrality) in &self.columns {
            built
                .sided(
                    column::Column::sided(
                        column::Side::Finite(*lower),
                        column::Side::Finite(*upper),
                        *integrality,
                    )
                    .ok()?,
                )
                .ok()?;
        }
        let id = |slot: usize| column::Id::new(slot as u32);
        let terms = |listed: &[(usize, i64)]| -> Vec<(column::Id, i64)> {
            listed.iter().map(|(slot, a)| (id(*slot), *a)).collect()
        };
        for (slot, (listed, range)) in self.rows.iter().enumerate() {
            built
                .row(
                    terms(listed),
                    *range,
                    core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                )
                .ok()?;
        }
        let last = self.levels.len().saturating_sub(1);
        for (place, (listed, held)) in self.levels.iter().enumerate() {
            let objective = built.objective(terms(listed)).ok()?;
            let level = level::Id::new(place as u32);
            let (row, position) = match (place == last, held) {
                (true, _) => (None, level::Position::Last),
                (false, Held::Line) => (None, level::Position::Earlier),
                (false, Held::Row) => (
                    Some(
                        built
                            .row(
                                terms(listed),
                                row::Range::AtMost(engine_column::Bounds::LIMIT),
                                core_row::Origin::Level(level),
                            )
                            .ok()?,
                    ),
                    level::Position::Earlier,
                ),
            };
            let continuous = listed.iter().any(|(slot, _)| {
                self.columns
                    .get(*slot)
                    .is_some_and(|(_, kind)| *kind == column::Integrality::Continuous)
            });
            let grid = match continuous {
                true => None,
                false => Some(1),
            };
            built
                .level(level::Level::new(
                    objective,
                    0,
                    grid,
                    level::Rule::Exact,
                    row,
                    position,
                ))
                .ok()?;
        }

        Some(built.build())
    }
}
