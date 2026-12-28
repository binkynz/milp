//! Sparse Gaussian elimination over exact rationals.
//!
//! Each step pivots in a shortest remaining equation, on its unknown with the fewest other
//! occurrences. That bounds the fill-in greedily without scanning the whole matrix. Ties break
//! towards the lowest index, so the order and the step count are deterministic.
//!
//! The step count estimates word operations: eliminating one unknown from one equation costs the
//! length of the multiplier times the total length of the pivot equation.
//!
//! # References
//!
//! - H. M. Markowitz (1957), "The elimination form of the inverse and its application to linear
//!   programming", *Management Science* 3(3):255-269.

use std::collections::BTreeSet;
use std::mem;

use num_bigint::BigInt;

use super::matrix::{Matrix, Row};
use super::solution::{ScaledSolution, SolveResult};
use super::{Error, Options};
use crate::integer::word;
use crate::rational::Rational;

/// Solves the system, charging every step to the limit in `options`.
pub(super) fn solve(
    matrix: &Matrix,
    constants: &[BigInt],
    options: &mut Options<'_>,
) -> Result<SolveResult<ScaledSolution>, Error> {
    let mut tableau = Tableau::new(matrix, constants);
    let mut pivots = Vec::with_capacity(matrix.dimension());
    while let Some((_, index)) = tableau.queue.pop_first() {
        options.spend(0)?;
        // An equation without unknowns either contradicts the others or repeats them.
        let pivot = tableau.take_pivot(index).ok_or(Error::Singular)?;
        tableau.eliminate(&pivot, options)?;
        pivots.push(pivot);
    }
    let markowitz_ops = tableau.steps;
    let values = substitute(&pivots, options)?;
    Ok(SolveResult {
        solution: ScaledSolution::from_rationals(&values),
        markowitz_ops,
    })
}

/// `terms * x = constant`, with terms sorted by column.
#[derive(Default)]
struct Equation {
    terms: Vec<(usize, Rational)>,
    constant: Rational,
}

/// An equation solved for `unknown`, whose coefficient is one and not listed.
struct Pivot {
    unknown: usize,
    equation: Equation,
}

/// The equations that have not been used as a pivot yet.
struct Tableau {
    equations: Vec<Equation>,
    /// Remaining equations by length, then index.
    queue: BTreeSet<(usize, usize)>,
    /// Remaining equations that mention each unknown.
    occurrences: Vec<BTreeSet<usize>>,
    /// Steps charged so far.
    steps: u64,
}

impl Tableau {
    fn new(matrix: &Matrix, constants: &[BigInt]) -> Self {
        let equations: Vec<Equation> = matrix
            .rows()
            .iter()
            .zip(constants)
            .map(|(row, constant)| Equation::new(row, constant))
            .collect();
        let mut queue = BTreeSet::new();
        let mut occurrences = vec![BTreeSet::new(); matrix.dimension()];
        for (index, equation) in equations.iter().enumerate() {
            queue.insert((equation.terms.len(), index));
            for &(column, _) in &equation.terms {
                if let Some(rows) = occurrences.get_mut(column) {
                    rows.insert(index);
                }
            }
        }
        Self {
            equations,
            queue,
            occurrences,
            steps: 0,
        }
    }

    /// Removes an equation and solves it for its rarest unknown, or returns `None` when it has no
    /// unknowns.
    fn take_pivot(&mut self, index: usize) -> Option<Pivot> {
        let mut equation = mem::take(self.equations.get_mut(index)?);
        let mut best: Option<(usize, usize)> = None;
        for (place, &(column, _)) in equation.terms.iter().enumerate() {
            let rows = self.occurrences.get_mut(column)?;
            rows.remove(&index);
            if best.is_none_or(|(fewest, _)| rows.len() < fewest) {
                best = Some((rows.len(), place));
            }
        }
        let (_, place) = best?;
        let (unknown, coefficient) = equation.terms.remove(place);
        let scale = coefficient.checked_recip()?;
        if scale != Rational::ONE {
            for (_, value) in &mut equation.terms {
                *value *= &scale;
            }
            equation.constant *= &scale;
        }
        Some(Pivot { unknown, equation })
    }

    /// Eliminates the unknown of `pivot` from every remaining equation.
    fn eliminate(&mut self, pivot: &Pivot, options: &mut Options<'_>) -> Result<(), Error> {
        let Some(dependents) = self.occurrences.get_mut(pivot.unknown).map(mem::take) else {
            return Ok(());
        };
        if dependents.is_empty() {
            return Ok(());
        }
        let source = &pivot.equation;
        let length = source
            .terms
            .iter()
            .map(|(_, value)| words(value))
            .fold(2 + words(&source.constant), u64::saturating_add);
        for index in dependents {
            let Some(target) = self.equations.get_mut(index) else {
                continue;
            };
            let Ok(place) = target
                .terms
                .binary_search_by_key(&pivot.unknown, |&(column, _)| column)
            else {
                continue;
            };
            self.queue.remove(&(target.terms.len(), index));
            let (_, factor) = target.terms.remove(place);
            let cost = words(&factor).saturating_mul(length);
            options.charge(cost)?;
            self.steps = self.steps.saturating_add(cost);
            target.subtract(&factor, source, |column, present| {
                if let Some(rows) = self.occurrences.get_mut(column) {
                    if present {
                        rows.insert(index);
                    } else {
                        rows.remove(&index);
                    }
                }
            });
            self.queue.insert((target.terms.len(), index));
        }
        Ok(())
    }
}

impl Equation {
    fn new(row: &Row, constant: &BigInt) -> Self {
        let narrow = row.narrow().iter();
        let wide = row.wide().iter();
        let mut terms: Vec<(usize, Rational)> = narrow
            .map(|&(column, value)| (column, Rational::from(value)))
            .chain(wide.map(|(column, value)| (*column, Rational::from(value.clone()))))
            .collect();
        terms.sort_unstable_by_key(|&(column, _)| column);
        Self {
            terms,
            constant: Rational::from(constant.clone()),
        }
    }

    /// Subtracts `factor * source`, reporting for each column of `source` whether it is present
    /// afterwards.
    fn subtract(&mut self, factor: &Rational, source: &Self, mut report: impl FnMut(usize, bool)) {
        let mut merged = Vec::with_capacity(self.terms.len() + source.terms.len());
        let mut own = mem::take(&mut self.terms).into_iter().peekable();
        for (column, coefficient) in &source.terms {
            while let Some(term) = own.next_if(|(other, _)| other < column) {
                merged.push(term);
            }
            let product = factor * coefficient;
            let value = match own.next_if(|(other, _)| other == column) {
                Some((_, value)) => value - product,
                None => -product,
            };
            report(*column, !value.is_zero());
            if !value.is_zero() {
                merged.push((*column, value));
            }
        }
        merged.extend(own);
        self.terms = merged;
        self.constant -= factor * &source.constant;
    }
}

/// Values of all unknowns, given one pivot for each in elimination order.
fn substitute(pivots: &[Pivot], options: &mut Options<'_>) -> Result<Vec<Rational>, Error> {
    let mut values = vec![Rational::ZERO; pivots.len()];
    for pivot in pivots.iter().rev() {
        options.spend(1 + word::usize_to_u64(pivot.equation.terms.len()))?;
        // Every other unknown of a pivot was eliminated later, so its value is already final.
        let known = pivot
            .equation
            .terms
            .iter()
            .filter_map(|(column, coefficient)| Some(coefficient * values.get(*column)?));
        let value = known.fold(pivot.equation.constant.clone(), |value, term| value - term);
        if let Some(slot) = values.get_mut(pivot.unknown) {
            *slot = value;
        }
    }
    Ok(values)
}

/// Size of a value in words, counting at least one for each part.
fn words(value: &Rational) -> u64 {
    match value.to_i128_parts() {
        Some((numerator, denominator)) => {
            let part = |part: i128| 1 + u64::from(part.unsigned_abs() > u128::from(u64::MAX));
            part(numerator) + part(denominator)
        }
        None => 2 + value.numerator().bits() / 64 + value.denominator().bits() / 64,
    }
}
