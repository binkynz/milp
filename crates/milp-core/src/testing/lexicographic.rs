//! Answer a tiny integer program's whole lexicographic question by trying every point, the tie order included, because a reduction that keeps only a best point can be checked against nothing less.

use milp_simplex::row;

use crate::model::{level, problem};
use crate::space::{point, solution};

// The best rank of a pure integer program by enumeration, with a point that has it: each level
// minimised over the points the levels before left, then held at its value loosened by its rule
// (the last level at its value), and among the points left the tie amounts that rank first.
#[derive(Clone, Copy, Debug)]
pub struct Lexicographic<'a> {
    problem: &'a problem::MipProblem,
}

impl<'a> Lexicographic<'a> {
    pub fn new(problem: &'a problem::MipProblem) -> Lexicographic<'a> {
        Lexicographic { problem }
    }

    // Every point of the boxes that meets every row.
    pub fn points(&self) -> Vec<point::Point> {
        let all = self.problem.columns().iter().fold(
            vec![Vec::new()],
            |points: Vec<Vec<i64>>, (_, listed)| {
                points
                    .iter()
                    .flat_map(|point| {
                        (listed.bounds().lower()..=listed.bounds().upper())
                            .map(|value| point.iter().copied().chain([value]).collect::<Vec<i64>>())
                    })
                    .collect()
            },
        );

        all.into_iter()
            .map(point::Point::new)
            .filter(|point| self.meets(point))
            .collect()
    }

    // Whether the point lies in every box and meets every row.
    pub fn meets(&self, point: &point::Point) -> bool {
        let boxed = point.values().len() == self.problem.columns().len()
            && self.problem.columns().iter().all(|(id, listed)| {
                point.value(id).is_some_and(|value| {
                    listed.bounds().lower() <= value && value <= listed.bounds().upper()
                })
            });

        boxed
            && self.problem.rows().iter().all(|(_, listed)| {
                let activity: i128 = listed
                    .terms()
                    .iter()
                    .map(|(column, a)| {
                        i128::from(*a) * i128::from(point.value(*column).unwrap_or(0))
                    })
                    .sum();
                match listed.range() {
                    row::Range::Equal(value) => activity == i128::from(value),
                    row::Range::AtLeast(value) => activity >= i128::from(value),
                    row::Range::AtMost(value) => activity <= i128::from(value),
                    row::Range::Between(between) => {
                        i128::from(between.lower()) <= activity
                            && activity <= i128::from(between.upper())
                    }
                }
            })
    }

    // The point's value at every level, constants included.
    pub fn values(&self, point: &point::Point) -> Vec<i128> {
        self.problem
            .objectives()
            .levels()
            .map(|(_, listed)| {
                let terms = self
                    .problem
                    .objectives()
                    .objective(listed.objective())
                    .map_or(&[][..], |objective| objective.terms());

                listed.offset()
                    + terms
                        .iter()
                        .map(|(column, c)| {
                            i128::from(*c) * i128::from(point.value(*column).unwrap_or(0))
                        })
                        .sum::<i128>()
            })
            .collect()
    }

    // The point's amount at every tie coordinate up to the last one any of `width` names.
    pub fn amounts(&self, point: &point::Point, width: usize) -> Vec<i64> {
        let mut amounts = vec![0_i64; width];
        for entry in self.problem.tie().entries() {
            let slot = usize::try_from(entry.coordinate().get()).unwrap_or(usize::MAX);
            if let Some(amount) = amounts.get_mut(slot) {
                *amount += entry.scale() * point.value(entry.column()).unwrap_or(0);
            }
        }

        amounts
    }

    // The tie coordinates the problem's entries span.
    pub fn width(&self) -> usize {
        self.problem
            .tie()
            .entries()
            .iter()
            .map(|entry| usize::try_from(entry.coordinate().get()).unwrap_or(0) + 1)
            .max()
            .unwrap_or(0)
    }

    // The best rank, its tie amounts over `width` coordinates, with a point that has it; none
    // where no point meets the rows.
    pub fn best(&self, width: usize) -> Option<(solution::Rank, point::Point)> {
        self.held(width, &[])
    }

    // The same with each level held at the limit given for it in place of the one its own least
    // value gives, as a solve that stopped a level early holds it; a level given none is held by
    // its rule. The levels' values are then the least under those holds.
    pub fn held(
        &self,
        width: usize,
        limits: &[Option<i128>],
    ) -> Option<(solution::Rank, point::Point)> {
        let (least, left) = self.finals(limits)?;
        let best = left
            .into_iter()
            .map(|point| (self.amounts(&point, width), point))
            .max_by(|(one, _), (other, _)| one.cmp(other))?;

        Some((solution::Rank::new(least, best.0), best.1))
    }

    // Each level's least value under the holds, and the points every hold and the last level's
    // value leave, among which the tie order decides.
    pub fn finals(&self, limits: &[Option<i128>]) -> Option<(Vec<i128>, Vec<point::Point>)> {
        let mut left = self.points();
        let mut least = Vec::new();
        for (place, (_, listed)) in self.problem.objectives().levels().enumerate() {
            let at = |point: &point::Point| self.values(point).get(place).copied();
            let value = left.iter().filter_map(at).min()?;
            least.push(value);
            let ruled = match listed.rule() {
                level::Rule::Exact => value,
                level::Rule::Tolerance {
                    numerator,
                    denominator,
                } => value + i128::from(numerator) * value.abs() / i128::from(denominator.max(1)),
                level::Rule::Absolute { amount } => value + amount,
            };
            let limit = match (listed.position(), limits.get(place).copied().flatten()) {
                (level::Position::Last, _) => value,
                (level::Position::Earlier, Some(given)) => given.max(value),
                (level::Position::Earlier, None) => ruled,
            };
            left.retain(|point| at(point).is_some_and(|value| value <= limit));
        }

        (!left.is_empty()).then_some((least, left))
    }
}
