use milp_core::cut::record;
use milp_core::testing::{enumerator, mixed};
use milp_simplex::row;

// Brute force for a learned row: every integer assignment of a mixed program the exact LP
// completes, with its values, against which a row over integer columns is read directly and a
// row with a continuous column at the least it takes over the assignment's completions.
#[derive(Clone, Debug)]
pub struct Checker {
    mixed: mixed::Mixed,
    completing: Vec<(Vec<i64>, Vec<i128>)>,
}

impl Checker {
    pub fn new(mixed: &mixed::Mixed) -> Checker {
        Checker {
            mixed: mixed.clone(),
            completing: enumerator::Enumerator::new(mixed)
                .completing()
                .unwrap_or_default(),
        }
    }

    // An assignment with a completion that breaks the row while its value at each level listed
    // is at most the limit given; none when the row holds at every such point.
    pub fn broken(&self, learned: &record::Conflict, limits: &[(usize, i128)]) -> Option<Vec<i64>> {
        let width = self.mixed.integers.len() + self.mixed.continuous.len();
        let dense: Vec<i64> = (0..width)
            .map(|slot| {
                learned
                    .row()
                    .terms()
                    .iter()
                    .find(|(id, _)| id.slot() == slot)
                    .map_or(0, |(_, a)| *a)
            })
            .collect();
        let lower = learned.row().lower();
        let within = |values: &[i128]| {
            limits
                .iter()
                .all(|(place, limit)| values.get(*place).unwrap() <= limit)
        };
        let integral = dense
            .iter()
            .skip(self.mixed.integers.len())
            .all(|a| *a == 0);

        if integral {
            return self
                .completing
                .iter()
                .filter(|(_, values)| within(values))
                .find(|(assignment, _)| {
                    let activity: i128 = dense
                        .iter()
                        .zip(assignment)
                        .map(|(a, x)| i128::from(*a) * i128::from(*x))
                        .sum();
                    activity < i128::from(lower)
                })
                .map(|(assignment, _)| assignment.clone());
        }
        self.completing
            .iter()
            .filter(|(_, values)| within(values))
            .find(|(assignment, _)| self.least(&dense, assignment) < i128::from(lower))
            .map(|(assignment, _)| assignment.clone())
    }

    // A whole point of the greatest value vector: the assignment and each continuous column at
    // the least its completions take. None when no assignment completes.
    pub fn worst(&self) -> Option<Vec<i64>> {
        let (assignment, _) = self.completing.iter().max_by_key(|(_, values)| values)?;
        let integers = self.mixed.integers.len();
        let width = integers + self.mixed.continuous.len();
        let completed = (integers..width).map(|slot| {
            let dense: Vec<i64> = (0..width).map(|place| i64::from(place == slot)).collect();
            i64::try_from(self.least(&dense, assignment)).unwrap()
        });

        Some(assignment.iter().copied().chain(completed).collect())
    }

    // The least a row takes over the completions of an integer assignment, exact: every row of
    // these programs holds at most one continuous column, with a coefficient of one, so each
    // continuous column's completions are an interval of its own, read from its box and rows.
    fn least(&self, dense: &[i64], assignment: &[i64]) -> i128 {
        let integers = self.mixed.integers.len();
        let fixed: i128 = dense
            .iter()
            .zip(assignment)
            .map(|(a, x)| i128::from(*a) * i128::from(*x))
            .sum();

        self.mixed
            .continuous
            .iter()
            .enumerate()
            .filter(|(place, _)| dense.get(integers + place).is_some_and(|a| *a != 0))
            .map(|(place, (lower, upper))| {
                let slot = integers + place;
                let (mut low, mut high) = (i128::from(*lower), i128::from(*upper));
                for (terms, range) in &self.mixed.rows {
                    let own = terms.get(slot).copied().unwrap();
                    if own == 0 {
                        continue;
                    }
                    assert!(
                        own == 1 && terms.iter().skip(integers).filter(|a| **a != 0).count() == 1,
                        "a row of one continuous column with a coefficient of one"
                    );
                    let rest: i128 = terms
                        .iter()
                        .zip(assignment)
                        .map(|(a, x)| i128::from(*a) * i128::from(*x))
                        .sum();
                    let (from, to) = match range {
                        row::Range::AtMost(upper) => (i128::MIN, i128::from(*upper) - rest),
                        row::Range::AtLeast(lower) => (i128::from(*lower) - rest, i128::MAX),
                        row::Range::Equal(value) => {
                            (i128::from(*value) - rest, i128::from(*value) - rest)
                        }
                        row::Range::Between(between) => (
                            i128::from(between.lower()) - rest,
                            i128::from(between.upper()) - rest,
                        ),
                    };
                    low = low.max(from);
                    high = high.min(to);
                }
                let a = i128::from(dense.get(slot).copied().unwrap());
                (a * low).min(a * high)
            })
            .sum::<i128>()
            + fixed
    }
}
