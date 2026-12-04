//! Draw tiny 0/1 programs with the greatest value among their open columns written as rows, as an epigraph column or as selectors, read by a level, by a row or by nothing, and say by enumeration at which levels those rows change what the level can reach, so a reader of those row shapes is checked against something that reads no shape.

use std::collections::BTreeSet;

use milp_simplex::{column as engine_column, row as engine_row};

use crate::model::{annotation, builder, column, level, problem, row};
use crate::testing::rng;

// A program of opening columns `p`, each gating an amount, `x − 2·p ≤ 0`, with the amounts
// asked for together, `Σ x = 2`; a value per opening column, whose greatest over the open ones
// the form writes as rows; one to three levels, the amounts' prices and the count of open
// columns in turn, each but the last held by a row; and the level at `at` reading the maximum
// as the usage says. The opening columns come first, then the amounts, then the form's columns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Maximum {
    pub values: Vec<i64>,
    pub prices: Vec<i64>,
    pub levels: usize,
    pub at: usize,
    pub form: Form,
    pub usage: Usage,
    pub asked: Asked,
}

impl Maximum {
    // The tags the program's rows carry.
    pub const GATE: u32 = 0;
    pub const COVER: u32 = 1;
    pub const ASKED: u32 = 2;
    pub const FORM: u32 = 3;
    pub const USE: u32 = 4;

    pub fn draw(seed: u64) -> Maximum {
        let mut rng = rng::Rng::new(seed, 0x3A41);
        let openings = usize::try_from(rng.range(2, 4)).unwrap_or(2);
        let least = i64::try_from(rng.range(0, 3)).unwrap_or(0);
        let values: Vec<i64> = (0..openings)
            .map(|slot| {
                // The first at the least value and the last above it, so the values differ.
                let above = match (slot, slot + 1 == openings) {
                    (0, _) => 0,
                    (_, true) => rng.range(1, 5),
                    (_, false) => rng.range(0, 5),
                };
                least + i64::try_from(above).unwrap_or(1)
            })
            .collect();
        let prices: Vec<i64> = (0..openings)
            .map(|_| i64::try_from(rng.range(1, 9)).unwrap_or(1))
            .collect();
        let levels = usize::try_from(rng.range(1, 3)).unwrap_or(1);
        let at = usize::try_from(rng.range(0, levels as u64 - 1)).unwrap_or(0);
        let pick = |drawn: u64, count: usize| usize::try_from(drawn).unwrap_or(0) % count;
        let form = Form::ALL
            .get(pick(rng.next(), Form::ALL.len()))
            .copied()
            .unwrap_or(Form::Plain);
        let usage = Usage::ALL
            .get(pick(rng.next(), Usage::ALL.len()))
            .copied()
            .unwrap_or(Usage::Unused);
        // One program in four asks for an open column, half of those under an annotation.
        let asked = match rng.range(0, 7) {
            0 => Asked::Bare,
            1 => Asked::Covered,
            _ => Asked::Nothing,
        };

        Maximum {
            values,
            prices,
            levels,
            at,
            form,
            usage,
            asked,
        }
    }

    pub fn openings(&self) -> usize {
        self.values.len()
    }

    pub fn least(&self) -> i64 {
        self.values.iter().copied().min().unwrap_or(0)
    }

    // What the form's columns are worth at their best with these opening columns open: the
    // epigraph column's least value, the greatest value among the open ones and the least value
    // of all with none open; the selectors' greatest sum of values above the least.
    pub fn greatest(&self, open: &[bool]) -> i64 {
        let best = self
            .values
            .iter()
            .zip(open)
            .filter(|(_, open)| **open)
            .map(|(value, _)| *value)
            .max()
            .unwrap_or(self.least());

        match self.form {
            Form::Plain | Form::Epigraph => best,
            Form::Selectors => best - self.least(),
        }
    }

    // Whether the rows that write the maximum are in use at the level in this place, by
    // enumeration: for some choice of open columns, what the level can reach under any hold of
    // the levels before it is not what it could reach with those rows left out.
    pub fn used(&self, problem: &problem::MipProblem, place: usize) -> bool {
        let form = Some(row::Tag::new(Maximum::FORM));

        (0..1_u32 << self.openings()).any(|mask| {
            let open: Vec<i64> = (0..self.openings())
                .map(|slot| i64::from(mask >> slot & 1 == 1))
                .collect();

            Frontier::of(problem, &open, place, None) != Frontier::of(problem, &open, place, form)
        })
    }

    // The program as the builder takes it.
    pub fn problem(&self) -> Option<problem::MipProblem> {
        let mut built = builder::Builder::new();
        let binary = engine_column::Bounds::new(0, 1).ok()?;
        let count = self.openings();
        let least = self.least();
        let top = self.values.iter().copied().max().unwrap_or(least);
        let opening: Vec<column::Id> = (0..count)
            .map(|_| built.column(binary, column::Integrality::Integer))
            .collect::<Result<_, _>>()
            .ok()?;
        let amount: Vec<column::Id> = (0..count)
            .map(|_| {
                built
                    .column(
                        engine_column::Bounds::new(0, 2).ok()?,
                        column::Integrality::Integer,
                    )
                    .ok()
            })
            .collect::<Option<_>>()?;
        let written: Vec<column::Id> = match self.form {
            Form::Plain => Vec::new(),
            Form::Epigraph => vec![
                built
                    .column(
                        engine_column::Bounds::new(least, top).ok()?,
                        column::Integrality::Continuous,
                    )
                    .ok()?,
            ],
            Form::Selectors => (0..count)
                .map(|_| built.column(binary, column::Integrality::Continuous))
                .collect::<Result<_, _>>()
                .ok()?,
        };
        let model = |tag: u32| row::Origin::Model(row::Tag::new(tag));
        let mut covers: Vec<Option<u32>> = Vec::new();

        for (gate, gated) in opening.iter().zip(&amount) {
            built
                .row(
                    vec![(*gate, -2), (*gated, 1)],
                    engine_row::Range::AtMost(0),
                    model(Maximum::GATE),
                )
                .ok()?;
            covers.push(None);
        }
        built
            .row(
                amount.iter().map(|id| (*id, 1)).collect(),
                engine_row::Range::Equal(2),
                model(Maximum::COVER),
            )
            .ok()?;
        covers.push(Some(0));
        if self.asked != Asked::Nothing {
            built
                .row(
                    opening.iter().map(|id| (*id, 1)).collect(),
                    engine_row::Range::AtLeast(1),
                    model(Maximum::ASKED),
                )
                .ok()?;
            covers.push(match self.asked {
                Asked::Covered => Some(1),
                Asked::Nothing | Asked::Bare => None,
            });
        }
        match self.form {
            Form::Plain => {}
            Form::Epigraph => {
                let floor = *written.first()?;
                for (gate, value) in opening.iter().zip(&self.values) {
                    let terms = [(*gate, least - *value), (floor, 1)]
                        .into_iter()
                        .filter(|(_, value)| *value != 0)
                        .collect();
                    built
                        .row(
                            terms,
                            engine_row::Range::AtLeast(least),
                            model(Maximum::FORM),
                        )
                        .ok()?;
                    covers.push(None);
                }
            }
            Form::Selectors => {
                for (gate, selector) in opening.iter().zip(&written) {
                    built
                        .row(
                            vec![(*gate, -1), (*selector, 1)],
                            engine_row::Range::AtMost(0),
                            model(Maximum::FORM),
                        )
                        .ok()?;
                    covers.push(None);
                }
                built
                    .row(
                        written.iter().map(|id| (*id, 1)).collect(),
                        engine_row::Range::AtMost(1),
                        model(Maximum::FORM),
                    )
                    .ok()?;
                covers.push(None);
            }
        }
        let beside = (*amount.first()?, 1);
        let used = match (self.form, self.usage, written.first()) {
            (Form::Epigraph, Usage::Bounded, Some(floor)) => Some((
                amount
                    .iter()
                    .map(|id| (*id, 1))
                    .chain([(*floor, 1)])
                    .collect::<Vec<_>>(),
                // The amounts sum to two, so this presses the column below its greatest value.
                engine_row::Range::AtMost(top + 1),
            )),
            (Form::Epigraph, Usage::Spoiled, Some(floor)) => Some((
                vec![beside, (*floor, 1)],
                engine_row::Range::between(least, top + 2).ok()?,
            )),
            (Form::Selectors, Usage::Bounded | Usage::Spoiled, Some(first)) => {
                Some((vec![beside, (*first, 1)], engine_row::Range::AtMost(3)))
            }
            _ => None,
        };
        if let Some((terms, range)) = used {
            built.row(terms, range, model(Maximum::USE)).ok()?;
            covers.push(None);
        }

        let reading: Vec<(column::Id, i64)> = match self.form {
            Form::Plain => Vec::new(),
            Form::Epigraph => written.iter().map(|id| (*id, 1)).collect(),
            Form::Selectors => written
                .iter()
                .zip(&self.values)
                .map(|(id, value)| (*id, least - *value))
                .filter(|(_, value)| *value != 0)
                .collect(),
        };
        let last = self.levels.saturating_sub(1);
        for place in 0..self.levels {
            let own: Vec<(column::Id, i64)> = match place % 2 {
                0 => amount
                    .iter()
                    .copied()
                    .zip(self.prices.iter().copied())
                    .collect(),
                _ => opening.iter().map(|id| (*id, 1)).collect(),
            };
            let alone = !reading.is_empty()
                && place == self.at
                && matches!(self.usage, Usage::Sole | Usage::Spoiled);
            let beside = place == self.at && self.usage == Usage::Mixed;
            let terms: Vec<(column::Id, i64)> = match (alone, beside) {
                (true, _) => reading.clone(),
                (false, true) => own.into_iter().chain(reading.iter().copied()).collect(),
                (false, false) => own,
            };
            let objective = built.objective(terms.clone()).ok()?;
            // A level that costs the epigraph column alone is held by a cap on the column.
            let capped = alone && self.form == Form::Epigraph;
            let (row, position) = match (place == last, capped) {
                (true, _) => (None, level::Position::Last),
                (false, true) => (None, level::Position::Earlier),
                (false, false) => {
                    let row = built
                        .row(
                            terms,
                            engine_row::Range::AtMost(engine_column::Bounds::LIMIT),
                            row::Origin::Level(level::Id::new(u32::try_from(place).ok()?)),
                        )
                        .ok()?;
                    covers.push(None);
                    (Some(row), level::Position::Earlier)
                }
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
                .ok()?;
        }
        built
            .annotate(annotation::Key::COVER_SET, annotation::Target::Rows, covers)
            .ok()?;

        Some(built.build())
    }
}

// Whether a row asks that one of the opening columns be open, `Σ p ≥ 1`: no such row, the row
// bare, or the row annotated as a cover set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Asked {
    Nothing,
    Bare,
    Covered,
}

impl Asked {
    pub const ALL: [Asked; 3] = [Asked::Nothing, Asked::Bare, Asked::Covered];
}

// How a program writes the greatest value among its open columns: not at all; as one column
// every opening column lifts to its value, `f − (v − least)·p ≥ least`; or as selectors, each
// under its opening column, `s − p ≤ 0`, that sum to at most one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Form {
    Plain,
    Epigraph,
    Selectors,
}

impl Form {
    pub const ALL: [Form; 3] = [Form::Plain, Form::Epigraph, Form::Selectors];
}

// What one level can reach with the leading columns fixed: over every whole point of the other
// columns' boxes that meets the rows no level names, the least vectors of the activities of the
// earlier levels' rows followed by the level's cost. An earlier level's row is held at some
// value once its level is, so two sets of rows give the level the same optimum under every such
// hold exactly when their frontiers are equal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frontier {
    least: BTreeSet<Vec<i128>>,
}

impl Frontier {
    // The level's in this place, by enumeration, with the model rows of this tag left out when
    // one is given. Empty where no point meets the rows or the place is no level's.
    pub fn of(
        problem: &problem::MipProblem,
        leading: &[i64],
        place: usize,
        without: Option<row::Tag>,
    ) -> Frontier {
        let named: BTreeSet<row::Id> = problem
            .objectives()
            .levels()
            .filter_map(|(_, listed)| listed.row())
            .collect();
        let kept: Vec<&row::Row> = problem
            .rows()
            .iter()
            .filter(|(id, _)| !named.contains(id))
            .map(|(_, listed)| listed)
            .filter(|listed| match (listed.origin(), without) {
                (row::Origin::Model(tag), Some(left)) => tag != left,
                _ => true,
            })
            .collect();
        let activity = |terms: &[(column::Id, i64)], point: &[i64]| -> i128 {
            terms
                .iter()
                .map(|(id, value)| {
                    i128::from(*value) * i128::from(point.get(id.slot()).copied().unwrap_or(0))
                })
                .sum()
        };
        let meets = |listed: &row::Row, point: &[i64]| {
            let sum = activity(listed.terms(), point);
            match listed.range() {
                engine_row::Range::Equal(value) => sum == i128::from(value),
                engine_row::Range::AtLeast(value) => sum >= i128::from(value),
                engine_row::Range::AtMost(value) => sum <= i128::from(value),
                engine_row::Range::Between(between) => {
                    sum >= i128::from(between.lower()) && sum <= i128::from(between.upper())
                }
            }
        };
        let points = problem.columns().iter().skip(leading.len()).fold(
            vec![leading.to_vec()],
            |points, (_, column)| {
                points
                    .iter()
                    .flat_map(|point| {
                        (column.bounds().lower()..=column.bounds().upper())
                            .map(|value| point.iter().copied().chain([value]).collect())
                    })
                    .collect()
            },
        );
        let earlier: Vec<&row::Row> = problem
            .objectives()
            .levels()
            .take(place)
            .filter_map(|(_, listed)| problem.rows().get(listed.row()?))
            .collect();
        let costs = problem
            .objectives()
            .levels()
            .nth(place)
            .and_then(|(_, listed)| problem.objectives().objective(listed.objective()))
            .map(|objective| objective.terms());
        let reached: BTreeSet<Vec<i128>> = points
            .iter()
            .filter(|point| kept.iter().all(|listed| meets(listed, point)))
            .filter_map(|point| {
                Some(
                    earlier
                        .iter()
                        .map(|listed| activity(listed.terms(), point))
                        .chain([activity(costs?, point)])
                        .collect(),
                )
            })
            .collect();
        let under = |low: &[i128], high: &[i128]| {
            low != high && low.iter().zip(high).all(|(low, high)| low <= high)
        };

        Frontier {
            least: reached
                .iter()
                .filter(|vector| !reached.iter().any(|other| under(other, vector)))
                .cloned()
                .collect(),
        }
    }
}

// What reads the maximum's columns beside the rows that write it: nothing; one level's costs
// alone; one level's costs beside its other costs; a row every level keeps that presses the
// epigraph's column below its greatest value, or, for selectors, a row the boxes imply beside
// another column; or one level's costs with one more row the boxes imply, on two sides for the
// epigraph's column and beside another column for a selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Usage {
    Unused,
    Sole,
    Mixed,
    Bounded,
    Spoiled,
}

impl Usage {
    pub const ALL: [Usage; 5] = [
        Usage::Unused,
        Usage::Sole,
        Usage::Mixed,
        Usage::Bounded,
        Usage::Spoiled,
    ];
}
