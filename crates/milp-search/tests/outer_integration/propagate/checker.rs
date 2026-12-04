use milp_core::space::change;
use milp_core::testing::{enumerator, mixed};
use milp_simplex::{bound, row};

// Brute force for a bound: every integer assignment of a mixed program the exact LP completes,
// with its values, against which a bound on an integer column is read directly and one on a
// continuous column at the range the column takes over the assignment's completions.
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

    // The checker over the assignments that put each integer column given at its value.
    pub fn holding(&self, held: &[(usize, i64)]) -> Checker {
        Checker {
            mixed: self.mixed.clone(),
            completing: self
                .completing
                .iter()
                .filter(|(assignment, _)| {
                    held.iter()
                        .all(|(slot, value)| assignment.get(*slot) == Some(value))
                })
                .cloned()
                .collect(),
        }
    }

    // Whether no assignment completes.
    pub fn is_empty(&self) -> bool {
        self.completing.is_empty()
    }

    // An assignment with a completion outside the bound while its value at each level listed is
    // at most the limit given; none when the bound holds at every such point.
    pub fn outside(&self, bound: change::Change, limits: &[(usize, i128)]) -> Option<Vec<i64>> {
        let slot = bound.column().slot();
        let value = i128::from(bound.value());

        self.completing
            .iter()
            .filter(|(_, values)| {
                limits
                    .iter()
                    .all(|(place, limit)| values.get(*place).unwrap() <= limit)
            })
            .find(|(assignment, _)| {
                let (low, high) = self.range(slot, assignment);
                match bound.side() {
                    bound::Side::Upper => high > value,
                    bound::Side::Lower => low < value,
                }
            })
            .map(|(assignment, _)| assignment.clone())
    }

    // A whole point of the greatest value vector: the assignment and each continuous column at
    // the least its completions take. None when no assignment completes.
    pub fn worst(&self) -> Option<Vec<i64>> {
        let (assignment, _) = self.completing.iter().max_by_key(|(_, values)| values)?;
        let integers = self.mixed.integers.len();
        let width = integers + self.mixed.continuous.len();
        let completed =
            (integers..width).map(|slot| i64::try_from(self.range(slot, assignment).0).unwrap());

        Some(assignment.iter().copied().chain(completed).collect())
    }

    // The range a column takes over the completions of an integer assignment, exact: an integer
    // column its value, and a continuous one an interval of its own, read from its box and rows,
    // since every row of these programs holds at most one continuous column, with a coefficient
    // of one.
    fn range(&self, slot: usize, assignment: &[i64]) -> (i128, i128) {
        let integers = self.mixed.integers.len();
        if let Some(value) = assignment.get(slot) {
            return (i128::from(*value), i128::from(*value));
        }
        let (lower, upper) = self.mixed.continuous.get(slot - integers).unwrap();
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
                row::Range::Equal(value) => (i128::from(*value) - rest, i128::from(*value) - rest),
                row::Range::Between(between) => (
                    i128::from(between.lower()) - rest,
                    i128::from(between.upper()) - rest,
                ),
            };
            low = low.max(from);
            high = high.min(to);
        }

        (low, high)
    }
}
