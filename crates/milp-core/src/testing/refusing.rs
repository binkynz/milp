//! Check that a domain refuses a point whose integer values alone break a row, because a heuristic may offer integer values with its continuous ones unclaimed, and that point's validity then rests on the domain checking every row the integer values decide.

use milp_simplex::row as engine_row;

use crate::control::work;
use crate::model::{column, problem, row};
use crate::space::{acceptor, point};

// For each row of a problem with an integer term, the point of the boxes that takes the row's
// activity furthest past each of its sides: its integer columns pushed that way, its continuous
// columns pushed the other way, every other column at its lower bound. The continuous columns
// then help the row as much as their boxes allow, so where that point still breaks the row no
// continuous values complete its integer values, and the domain must refuse it.
#[derive(Clone, Copy, Debug)]
pub struct Refusing<'p> {
    problem: &'p problem::MipProblem,
}

impl<'p> Refusing<'p> {
    pub fn new(problem: &'p problem::MipProblem) -> Refusing<'p> {
        Refusing { problem }
    }

    // The breaking points checked, or the first one the domain took.
    pub fn check<A: acceptor::Acceptor>(&self, acceptor: &A) -> Result<usize, point::Point> {
        let mut checked = 0;
        for point in self.breaking() {
            if acceptor.accept(&point, &mut work::Meter::default()).is_ok() {
                return Err(point);
            }
            checked += 1;
        }

        Ok(checked)
    }

    // The points that break a row whatever its continuous columns take.
    pub fn breaking(&self) -> Vec<point::Point> {
        self.rows(|_| true)
    }

    // Those of the breaking points that come from a row with a continuous term.
    pub fn mixed(&self) -> usize {
        self.rows(|row| {
            row.terms()
                .iter()
                .any(|(id, _)| self.integrality(*id) != Some(column::Integrality::Integer))
        })
        .len()
    }

    fn integrality(&self, id: column::Id) -> Option<column::Integrality> {
        self.problem
            .columns()
            .get(id)
            .map(|column| column.integrality())
    }

    fn rows(&self, taken: impl Fn(&row::Row) -> bool) -> Vec<point::Point> {
        let columns = self.problem.columns();
        let lower: Vec<i64> = columns
            .iter()
            .map(|(_, column)| column.bounds().lower())
            .collect();
        self.problem
            .rows()
            .iter()
            .filter(|(_, row)| {
                taken(row)
                    && row
                        .terms()
                        .iter()
                        .any(|(id, _)| self.integrality(*id) == Some(column::Integrality::Integer))
            })
            .flat_map(|(_, row)| {
                let (low, high) = match row.range() {
                    engine_row::Range::AtMost(upper) => (None, Some(upper)),
                    engine_row::Range::AtLeast(lower) => (Some(lower), None),
                    engine_row::Range::Between(between) => {
                        (Some(between.lower()), Some(between.upper()))
                    }
                    engine_row::Range::Equal(value) => (Some(value), Some(value)),
                };
                // `up` pushes the integer terms' activity up and the continuous terms' down.
                let pushed = |up: bool| {
                    let mut values = lower.clone();
                    for (id, value) in row.terms() {
                        if let (Some(slot), Some(column)) =
                            (values.get_mut(id.slot()), columns.get(*id))
                        {
                            let integer = column.integrality() == column::Integrality::Integer;
                            *slot = match ((*value > 0) == up) == integer {
                                true => column.bounds().upper(),
                                false => column.bounds().lower(),
                            };
                        }
                    }
                    let activity: i128 = row
                        .terms()
                        .iter()
                        .map(|(id, value)| {
                            i128::from(*value)
                                * i128::from(values.get(id.slot()).copied().unwrap_or(0))
                        })
                        .sum();
                    (values, activity)
                };
                let (above, most) = pushed(true);
                let (below, least) = pushed(false);
                let over = high.filter(|high| most > i128::from(*high)).map(|_| above);
                let under = low.filter(|low| least < i128::from(*low)).map(|_| below);

                over.into_iter().chain(under).map(point::Point::new)
            })
            .collect()
    }
}
