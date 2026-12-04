//! Optimality of a basis by the signs of its exact reduced costs.
//!
//! # References
//!
//! - George B. Dantzig (1963). Linear Programming and Extensions. Princeton University Press, Princeton, NJ.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, Zero as _};

use milp_exact::dixon;
use milp_simplex::basis;

use crate::completion::reduced;

/// Exact rational optimality verifier for a basis of a [`reduced::Reduced`] completion LP.
#[derive(Clone, Copy, Debug)]
pub struct Certificate<'r> {
    reduced: &'r reduced::Reduced,
    costs: &'r [i64],
    columns: &'r [basis::Status],
    rows: &'r [basis::Status],
    limit: u64,
}

impl<'r> Certificate<'r> {
    /// Creates an optimality certificate checker for the given reduced LP, costs, and basis.
    pub fn new(
        reduced: &'r reduced::Reduced,
        costs: &'r [i64],
        columns: &'r [basis::Status],
        rows: &'r [basis::Status],
    ) -> Certificate<'r> {
        Certificate {
            reduced,
            costs,
            columns,
            rows,
            limit: u64::MAX,
        }
    }

    /// Limits fallback rational elimination steps to `limit`.
    pub fn limited(self, limit: u64) -> Certificate<'r> {
        Certificate { limit, ..self }
    }

    /// Returns `true` when exact rational duals verify non-negative/non-positive reduced-cost signs.
    pub fn holds(&self) -> bool {
        self.duals_scaled()
            .is_some_and(|(duals, common_den)| self.signed_scaled(&duals, &common_den))
    }

    // One dual per line at a side as integer numerators sharing a positive common denominator,
    // solved from one equation per basic column; none where the system is singular or leaves a
    // dual unsolved.
    fn duals_scaled(&self) -> Option<(BTreeMap<usize, BigInt>, BigInt)> {
        let lines = self.reduced.lines();
        let nonbasic: Vec<usize> = self
            .rows
            .iter()
            .enumerate()
            .filter(|(_, status)| **status != basis::Status::Basic)
            .map(|(at, _)| at)
            .collect();
        let mut by_column: BTreeMap<usize, BTreeMap<usize, BigRational>> = BTreeMap::new();
        for &at in &nonbasic {
            let line = lines.get(at)?;
            for &(place, a) in line.terms() {
                if self.columns.get(place) == Some(&basis::Status::Basic) {
                    by_column
                        .entry(place)
                        .or_default()
                        .insert(at, Certificate::rational(i128::from(a)));
                }
            }
        }
        let equations = self
            .columns
            .iter()
            .enumerate()
            .filter(|(_, status)| **status == basis::Status::Basic)
            .map(|(column, _)| {
                let terms = by_column.remove(&column).unwrap_or_default();
                let cost = self.costs.get(column).copied().unwrap_or(0);

                (terms, Certificate::rational(i128::from(cost)))
            })
            .collect();
        let (solved, common_den) = System::limited(equations, self.limit).solve_scaled()?;

        nonbasic
            .iter()
            .all(|at| solved.contains_key(at))
            .then_some((solved, common_den))
    }

    // Every line's dual and every nonbasic column's reduced cost of the sign its status allows.
    #[cfg(test)]
    fn signed(&self, duals: &BTreeMap<usize, BigRational>) -> bool {
        let common_den = Certificate::common_denom(duals.values());
        let dual_nums: BTreeMap<usize, BigInt> = duals
            .iter()
            .map(|(&at, dual)| (at, Certificate::scale_to(dual, &common_den)))
            .collect();

        self.signed_scaled(&dual_nums, &common_den)
    }

    fn signed_scaled(&self, dual_nums: &BTreeMap<usize, BigInt>, common_den: &BigInt) -> bool {
        if !common_den.is_positive() {
            return false;
        }
        let lines = self.reduced.lines();
        let rows = dual_nums.iter().all(|(at, dual)| {
            let Some(line) = lines.get(*at) else {
                return false;
            };
            line.lower() == line.upper()
                || match self.rows.get(*at) {
                    Some(basis::Status::Lower) => !dual.is_negative(),
                    Some(basis::Status::Upper) => !dual.is_positive(),
                    Some(basis::Status::Basic) | None => false,
                }
        });
        let mut reduced: Vec<BigInt> = if common_den.is_one() {
            self.costs.iter().map(|&cost| BigInt::from(cost)).collect()
        } else {
            self.costs
                .iter()
                .map(|&cost| BigInt::from(cost) * common_den)
                .collect()
        };
        for (at, dual) in dual_nums {
            if dual.is_zero() {
                continue;
            }
            for (place, a) in lines.get(*at).map_or(&[][..], |line| line.terms()) {
                if let Some(cost) = reduced.get_mut(*place) {
                    *cost -= dual * i128::from(*a);
                }
            }
        }
        let columns = self
            .reduced
            .continuous()
            .iter()
            .zip(self.columns)
            .zip(&reduced)
            .enumerate()
            .all(|(at, (((_, lower, upper), status), cost))| {
                lower == upper
                    || match (self.reduced.open(at), status) {
                        (true, _) | (false, basis::Status::Basic) => cost.is_zero(),
                        (false, basis::Status::Lower) => !cost.is_negative(),
                        (false, basis::Status::Upper) => !cost.is_positive(),
                    }
            });

        rows && columns && reduced.len() == self.columns.len()
    }

    fn lcm(a: &BigInt, b: &BigInt) -> BigInt {
        milp_exact::rational::Rational::lcm(a, b)
    }

    fn common_denom<'a>(values: impl Iterator<Item = &'a BigRational>) -> BigInt {
        let denoms: BTreeSet<&BigInt> = values
            .filter(|value| !value.is_zero() && !value.denom().is_one())
            .map(BigRational::denom)
            .collect();

        denoms
            .into_iter()
            .fold(BigInt::one(), |acc, den| Certificate::lcm(&acc, den))
    }

    fn scale_to(value: &BigRational, common_den: &BigInt) -> BigInt {
        if value.is_zero() {
            BigInt::zero()
        } else if common_den.is_one() || value.denom() == common_den {
            value.numer().clone()
        } else if value.denom().is_one() {
            value.numer() * common_den
        } else {
            value.numer() * (common_den / value.denom())
        }
    }

    fn rational(value: i128) -> BigRational {
        BigRational::from_integer(BigInt::from(value))
    }
}

/// Square sparse rational linear system solved via [`milp_exact::dixon`] with elimination fallback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct System {
    equations: Vec<(BTreeMap<usize, BigRational>, BigRational)>,
    limit: u64,
}

impl System {
    /// Creates an unconstrained rational linear system from `(terms, rhs)` equations.
    pub fn new(equations: Vec<(BTreeMap<usize, BigRational>, BigRational)>) -> System {
        System::limited(equations, u64::MAX)
    }

    /// Creates a rational linear system whose fallback elimination is capped at `limit` steps.
    pub fn limited(
        equations: Vec<(BTreeMap<usize, BigRational>, BigRational)>,
        limit: u64,
    ) -> System {
        System { equations, limit }
    }

    // Each unknown's value as integer numerators sharing a positive common denominator, or none
    // when the system is singular, inconsistent, or its elimination passes the limit.
    pub(super) fn solve_scaled(self) -> Option<(BTreeMap<usize, BigInt>, BigInt)> {
        if self.limit == u64::MAX
            && let Some(dixon_solution) = System::solve_dixon(&self.equations)
        {
            return Some(dixon_solution);
        }

        let solved = self.solve_elimination()?;
        let common_den = Certificate::common_denom(solved.values());
        let nums = solved
            .into_iter()
            .map(|(k, v)| (k, Certificate::scale_to(&v, &common_den)))
            .collect();

        Some((nums, common_den))
    }

    /// Solves the system exactly over the rationals, returning `None` if singular or over limit.
    pub fn solve(self) -> Option<BTreeMap<usize, BigRational>> {
        if self.limit == u64::MAX
            && let Some((nums, common_den)) = System::solve_dixon(&self.equations)
        {
            let rational = if common_den.is_one() {
                nums.into_iter()
                    .map(|(k, n)| (k, BigRational::from_integer(n)))
                    .collect()
            } else {
                nums.into_iter()
                    .map(|(k, n)| {
                        let value = if n.is_zero() {
                            BigRational::zero()
                        } else {
                            BigRational::new(n, common_den.clone())
                        };
                        (k, value)
                    })
                    .collect()
            };
            return Some(rational);
        }

        self.solve_elimination()
    }

    fn solve_dixon(
        equations: &[(BTreeMap<usize, BigRational>, BigRational)],
    ) -> Option<(BTreeMap<usize, BigInt>, BigInt)> {
        if equations.is_empty() {
            return Some((BTreeMap::new(), BigInt::one()));
        }
        let mut key_set = BTreeSet::new();
        for (terms, rhs) in equations {
            if !rhs.is_integer() || !terms.values().all(BigRational::is_integer) {
                return None;
            }
            key_set.extend(terms.keys().copied());
        }
        let keys: Vec<usize> = key_set.into_iter().collect();
        if keys.len() != equations.len() {
            return None;
        }

        let mut int_rows = Vec::with_capacity(equations.len());
        let mut int_rhs = Vec::with_capacity(equations.len());
        for (terms, rhs) in equations {
            let mut row = Vec::with_capacity(terms.len());
            for (col, val) in terms {
                let dense = keys.binary_search(col).ok()?;
                row.push((dense, val.numer().clone()));
            }
            int_rows.push(row);
            int_rhs.push(rhs.numer().clone());
        }

        let (nums, common_den) = dixon::solve_bigint_scaled(keys.len(), &int_rows, &int_rhs)?;
        Some((keys.into_iter().zip(nums).collect(), common_den))
    }

    fn solve_elimination(self) -> Option<BTreeMap<usize, BigRational>> {
        let limit = self.limit;
        let mut spent = 0_u64;
        let mut rows: Vec<Option<(BTreeMap<usize, BigRational>, BigRational)>> =
            self.equations.into_iter().map(Some).collect();
        let mut by_len: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut col_rows: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for (row_id, slot) in rows.iter().enumerate() {
            let Some((terms, _)) = slot else {
                continue;
            };
            by_len.insert((terms.len(), row_id));
            for &col in terms.keys() {
                col_rows.entry(col).or_default().insert(row_id);
            }
        }

        let mut pivots: Vec<(usize, BTreeMap<usize, BigRational>, BigRational)> = Vec::new();
        while let Some(&(len, row_id)) = by_len.first() {
            by_len.remove(&(len, row_id));
            let Some((terms, rhs)) = rows.get_mut(row_id).and_then(Option::take) else {
                continue;
            };
            for &col in terms.keys() {
                if let Some(set) = col_rows.get_mut(&col) {
                    set.remove(&row_id);
                }
            }
            let Some((unknown, coefficient)) = terms
                .iter()
                .next()
                .map(|(unknown, a)| (*unknown, a.clone()))
            else {
                if !rhs.is_zero() {
                    return None;
                }
                continue;
            };
            let terms: BTreeMap<usize, BigRational> = terms
                .into_iter()
                .map(|(other, a)| (other, a / &coefficient))
                .collect();
            let rhs = rhs / &coefficient;
            let dependents: Vec<usize> = col_rows
                .remove(&unknown)
                .map(|set| set.into_iter().collect())
                .unwrap_or_default();
            // With no limit nothing is counted, so an unlimited solve runs as it did.
            if limit < u64::MAX && !dependents.is_empty() {
                let size = terms
                    .values()
                    .chain([&rhs])
                    .map(System::words)
                    .fold(0_u64, u64::saturating_add);
                for &dep_id in &dependents {
                    if let Some(Some((row, _))) = rows.get(dep_id)
                        && let Some(factor) = row.get(&unknown)
                    {
                        spent = spent.saturating_add(System::words(factor).saturating_mul(size));
                    }
                }
                if spent > limit {
                    return None;
                }
            }
            for dep_id in dependents {
                let Some(slot) = rows.get_mut(dep_id) else {
                    continue;
                };
                let Some((mut dep_terms, dep_rhs)) = slot.take() else {
                    continue;
                };
                let old_len = dep_terms.len();
                by_len.remove(&(old_len, dep_id));
                let Some(factor) = dep_terms.remove(&unknown) else {
                    by_len.insert((old_len, dep_id));
                    *slot = Some((dep_terms, dep_rhs));
                    continue;
                };
                for (other, a) in &terms {
                    if *other == unknown {
                        continue;
                    }
                    let entry = dep_terms
                        .remove(other)
                        .unwrap_or_else(|| BigRational::from_integer(BigInt::from(0)))
                        - &factor * a;
                    if !entry.is_zero() {
                        dep_terms.insert(*other, entry);
                        col_rows.entry(*other).or_default().insert(dep_id);
                    } else if let Some(set) = col_rows.get_mut(other) {
                        set.remove(&dep_id);
                    }
                }
                let new_rhs = dep_rhs - factor * &rhs;
                by_len.insert((dep_terms.len(), dep_id));
                *slot = Some((dep_terms, new_rhs));
            }
            pivots.push((unknown, terms, rhs));
        }

        pivots
            .iter()
            .rev()
            .try_fold(BTreeMap::new(), |mut solved, (unknown, terms, rhs)| {
                let value = terms
                    .iter()
                    .filter(|(other, _)| *other != unknown)
                    .try_fold(rhs.clone(), |sum, (other, a)| {
                        solved.get(other).map(|known: &BigRational| sum - a * known)
                    })?;
                solved.insert(*unknown, value);
                Some(solved)
            })
    }

    // A rational's size: its numerator's and denominator's 64-bit words.
    fn words(value: &BigRational) -> u64 {
        (value.numer().bits() / 64) + (value.denom().bits() / 64) + 2
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_simplex::{basis, column, row};

    use crate::completion;
    use crate::model::column as core_column;
    use crate::model::row as core_row;
    use crate::model::{builder, level};
    use crate::space::point;

    fn rat(n: i64, d: i64) -> BigRational {
        BigRational::new(BigInt::from(n), BigInt::from(d))
    }

    #[test]
    fn sparse_system_solves_cancels_and_enforces_limit() {
        let eq0 = BTreeMap::from([(0, rat(2, 1)), (1, rat(1, 1))]);
        let eq1 = BTreeMap::from([(0, rat(4, 1)), (1, rat(2, 1)), (2, rat(3, 1))]);
        let eq2 = BTreeMap::from([(1, rat(1, 1)), (2, rat(-1, 1))]);
        let equations = vec![
            (eq0.clone(), rat(5, 1)),
            (eq1.clone(), rat(13, 1)),
            (eq2.clone(), rat(1, 1)),
        ];
        let solved = super::System::new(equations.clone()).solve().unwrap();
        assert_eq!(solved.get(&0), Some(&rat(3, 2)));
        assert_eq!(solved.get(&1), Some(&rat(2, 1)));
        assert_eq!(solved.get(&2), Some(&rat(1, 1)));

        // Tight work limit stops elimination cleanly.
        assert_eq!(super::System::limited(equations, 1).solve(), None);
    }

    #[test]
    fn certificate_duals_verifies_multi_row_optimum() {
        let mut built = builder::Builder::new();
        let x0 = built
            .column(
                column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Continuous,
            )
            .unwrap();
        let x1 = built
            .column(
                column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Continuous,
            )
            .unwrap();
        built
            .row(
                vec![(x0, 1), (x1, 1)],
                row::Range::AtLeast(4),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(x0, 2), (x1, 1)],
                row::Range::AtLeast(6),
                core_row::Origin::Model(core_row::Tag::new(1)),
            )
            .unwrap();
        let objective = built.objective(vec![(x0, 3), (x1, 2)]).unwrap();
        built
            .level(level::Level::new(
                objective,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = built.build();
        let reduced = completion::reduced::Reduced::read(
            &problem,
            &point::Point::new(vec![0, 0]),
            completion::Boxes::Steering,
        )
        .unwrap();
        let cert = super::Certificate::new(
            &reduced,
            &[3, 2],
            &[basis::Status::Basic, basis::Status::Basic],
            &[basis::Status::Lower, basis::Status::Lower],
        );
        assert!(cert.holds());
    }

    #[test]
    fn certificate_signed_checks_distinct_fractional_duals_fixed_and_open_columns() {
        let mut built = builder::Builder::new();
        let x0 = built
            .column(
                column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Continuous,
            )
            .unwrap();
        let x1 = built
            .column(
                column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Continuous,
            )
            .unwrap();
        let x2 = built
            .column(
                column::Bounds::new(5, 5).unwrap(),
                core_column::Integrality::Continuous,
            )
            .unwrap();
        let x3 = built
            .sided(
                core_column::Column::sided(
                    core_column::Side::Free,
                    core_column::Side::Free,
                    core_column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        // Rows 0 and 1 drive distinct denominators (2 and 3, common_den = 6):
        // y = [1/2, 2/3, 0] -> A^T y = [2*1/2 + 3*2/3, 1*1/2 - 3*2/3, 1/2, 4*1/2 + 3*2/3]
        //                             = [3, -3/2, 1/2, 4].
        built
            .row(
                vec![(x0, 2), (x1, 1), (x2, 1), (x3, 4)],
                row::Range::AtLeast(10),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(x0, 3), (x1, -3), (x3, 3)],
                row::Range::AtLeast(6),
                core_row::Origin::Model(core_row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(x1, 1)],
                row::Range::AtMost(8),
                core_row::Origin::Model(core_row::Tag::new(2)),
            )
            .unwrap();
        let objective = built
            .objective(vec![(x0, 4), (x1, -1), (x2, -9), (x3, 4)])
            .unwrap();
        built
            .level(level::Level::new(
                objective,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = built.build();
        let reduced = completion::reduced::Reduced::read(
            &problem,
            &point::Point::new(vec![0, 0, 5, 0]),
            completion::Boxes::Limit,
        )
        .unwrap();

        let duals = BTreeMap::from([(0, rat(1, 2)), (1, rat(2, 3)), (2, rat(0, 1))]);
        let statuses = [
            basis::Status::Lower,
            basis::Status::Upper,
            basis::Status::Lower,
            basis::Status::Basic,
        ];
        let row_statuses = [
            basis::Status::Lower,
            basis::Status::Lower,
            basis::Status::Upper,
        ];

        // x0: d = 4 - 3 = +1 >= 0 (Lower OK); x1: d = -1 - (-3/2) = +1/2 fails Upper (<= 0),
        // while cost = -2 gives d = -2 - (-3/2) = -1/2 <= 0 (Upper OK);
        // x2: fixed [5, 5] ignores -9 - 1/2 < 0; x3: open free side needs d = 0 (4 - 4 = 0).
        let failing_cost =
            super::Certificate::new(&reduced, &[4, -1, -9, 4], &statuses, &row_statuses);
        assert!(!failing_cost.signed(&duals));

        let passing = super::Certificate::new(&reduced, &[4, -2, -9, 4], &statuses, &row_statuses);
        assert!(passing.signed(&duals));

        // Open free column x3 with nonzero reduced cost (cost 5 => d = 1) must be rejected.
        let nonzero_open =
            super::Certificate::new(&reduced, &[4, -2, -9, 5], &statuses, &row_statuses);
        assert!(!nonzero_open.signed(&duals));

        // Wrong dual sign on row 0 (Lower with negative dual) must be rejected.
        let neg_dual = BTreeMap::from([(0, rat(-1, 2)), (1, rat(2, 3)), (2, rat(0, 1))]);
        assert!(!passing.signed(&neg_dual));
    }
}
