//! Reconstruction of a rational vector from its base-`p` digits.
//!
//! Unknowns are handled one after another over a common denominator that grows as needed: after
//! multiplying a residue by the denominator found so far, most unknowns are already small integers
//! and need no Euclidean run. An attempt stops at the first unknown that has no small fraction, and
//! the next attempt starts there, so premature attempts are cheap.

use num_bigint::{BigInt, BigUint};

use super::euclid::Euclid;
use super::evaluate::Evaluator;
use super::field::{DIGIT_BITS, Field};
use crate::integer::word;
use crate::linear::solution::ScaledSolution;
use crate::linear::{Error, Options};

/// The digits found so far, one row of `unknowns` digits per lifting step.
pub(super) struct Digits<F> {
    pub(super) unknowns: usize,
    pub(super) values: Vec<F>,
}

impl<F> Digits<F> {
    /// Number of lifting steps.
    pub(super) fn steps(&self) -> usize {
        self.values.len() / self.unknowns
    }
}

/// A known factor of the denominator.
#[derive(Clone, Copy)]
pub(super) struct Hint<'a> {
    pub(super) denominator: &'a BigInt,
    /// Steps by which the modulus exceeds the denominator.
    pub(super) margin: usize,
}

/// Limits that make the reconstructed fraction unique.
struct Bounds {
    modulus: BigUint,
    /// Largest numerator over the common denominator.
    numerator: BigUint,
    /// Largest factor by which the common denominator may grow.
    growth: BigUint,
}

impl Bounds {
    /// Splits the modulus between numerators and denominators. A hint supplies most of the
    /// denominator, which leaves more room for numerators.
    fn new<F: Field>(steps: usize, hint: Option<Hint<'_>>) -> Option<Self> {
        let modulus = BigUint::from(F::MODULUS).pow(u32::try_from(steps).ok()?);
        let half: BigUint = &modulus >> 1_u32;
        let (numerator, growth) = match hint {
            Some(hint) => {
                let bits = (hint.margin * usize::try_from(DIGIT_BITS).ok()?) / 2;
                (&half >> bits, BigUint::from(1_u32) << bits)
            }
            None => (half.sqrt(), half.sqrt()),
        };
        Some(Self {
            modulus,
            numerator,
            growth,
        })
    }
}

/// Buffers shared by all attempts of one lift.
pub(super) struct Reconstructor<F> {
    evaluator: Evaluator<F>,
    euclid: Euclid,
    /// Digits of one unknown.
    column: Vec<F>,
    /// Unknown to start with: the one that failed last.
    start: usize,
}

impl<F: Field> Reconstructor<F> {
    pub(super) fn new() -> Self {
        Self {
            evaluator: Evaluator::new(),
            euclid: Euclid::default(),
            column: Vec::new(),
            start: 0,
        }
    }

    /// Reads the digits as non-negative integers.
    pub(super) fn integers(
        &mut self,
        digits: &Digits<F>,
        options: &mut Options<'_>,
    ) -> Result<ScaledSolution, Error> {
        let mut numerators = Vec::with_capacity(digits.unknowns);
        for unknown in 0..digits.unknowns {
            options.spend(evaluation_cost(digits.steps()))?;
            numerators.push(self.value(digits, unknown));
        }
        Ok(ScaledSolution::new(numerators, BigInt::from(1)))
    }

    /// Finds the only solution within the bounds that fits the digits, or returns `None` when there
    /// is none. The result is a candidate: more digits may refute it.
    pub(super) fn fractions(
        &mut self,
        digits: &Digits<F>,
        hint: Option<Hint<'_>>,
        options: &mut Options<'_>,
    ) -> Result<Option<ScaledSolution>, Error> {
        let Some(mut bounds) = Bounds::new::<F>(digits.steps(), hint) else {
            return Ok(None);
        };
        let mut denominator = hint.map_or_else(|| BigInt::from(1), |hint| hint.denominator.clone());
        let unknowns = digits.unknowns;
        // Each numerator with the factor by which its unknown extended the denominator.
        let mut parts = Vec::with_capacity(unknowns);
        let order = (self.start..unknowns).chain(0..self.start);
        for unknown in order {
            options.spend(evaluation_cost(digits.steps()))?;
            let value = self.value(digits, unknown) * &denominator;
            let Some((numerator, growth)) = self.fraction(&value, &bounds) else {
                self.start = unknown;
                return Ok(None);
            };
            if let Some(growth) = &growth {
                denominator *= growth;
                bounds.growth /= growth.magnitude();
            }
            parts.push((unknown, numerator, growth));
        }

        let mut numerators = vec![BigInt::ZERO; unknowns];
        let mut missing = BigInt::from(1);
        for (unknown, numerator, growth) in parts.into_iter().rev() {
            if let Some(slot) = numerators.get_mut(unknown) {
                *slot = numerator * &missing;
            }
            if let Some(growth) = growth {
                missing *= growth;
            }
        }
        // Without a hint the denominator only grew by factors that some unknown needed.
        Ok(Some(if hint.is_some() {
            ScaledSolution::reduce(numerators, denominator)
        } else {
            ScaledSolution::new(numerators, denominator)
        }))
    }

    /// The integer whose digits belong to `unknown`.
    fn value(&mut self, digits: &Digits<F>, unknown: usize) -> BigInt {
        let column = digits.values.iter().skip(unknown).step_by(digits.unknowns);
        self.column.clear();
        self.column.extend(column.copied());
        self.evaluator.evaluate(&self.column)
    }

    /// The fraction within the bounds congruent to a non-negative `value`, with its denominator
    /// unless that is one.
    fn fraction(&mut self, value: &BigInt, bounds: &Bounds) -> Option<(BigInt, Option<BigInt>)> {
        let residue = value.magnitude() % &bounds.modulus;
        if residue <= bounds.numerator {
            return Some((BigInt::from(residue), None));
        }
        let opposite = &bounds.modulus - &residue;
        if opposite <= bounds.numerator {
            return Some((-BigInt::from(opposite), None));
        }
        let (numerator, growth) =
            self.euclid
                .fraction(&residue, &bounds.modulus, &bounds.numerator, &bounds.growth)?;
        Some((numerator, Some(growth)))
    }
}

/// Estimated word operations of evaluating and reducing one unknown.
fn evaluation_cost(steps: usize) -> u64 {
    let steps = word::usize_to_u64(steps);
    steps.saturating_mul(steps).saturating_add(1)
}
