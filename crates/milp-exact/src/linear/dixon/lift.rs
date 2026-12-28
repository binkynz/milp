//! The lifting loop and its schedule of reconstruction attempts.

use num_bigint::BigInt;

use super::Problem;
use super::bound::max_steps;
use super::factor::{Factor, Side};
use super::field::{DIGIT_BITS, Field};
use super::reconstruct::{Digits, Hint, Reconstructor};
use super::residual::Residuals;
use crate::integer::word;
use crate::linear::solution::ScaledSolution;
use crate::linear::{Error, Options};

/// Lifts the solution of `problem` until a reconstruction satisfies the system exactly, or returns
/// `None` when the step bound is reached first.
pub(super) fn lift<F: Field>(
    factor: &Factor<F>,
    side: Side,
    problem: &Problem<'_>,
    options: &mut Options<'_>,
) -> Result<Option<ScaledSolution>, Error> {
    let &Problem {
        matrix, constants, ..
    } = problem;
    let unknowns = matrix.dimension();
    let schedule = Schedule::new(max_steps::<F>(matrix, constants), problem);
    let cost = word::usize_to_u64(unknowns + matrix.entries() + factor.entries());

    let mut residuals = Residuals::new(constants);
    let mut digits = Digits {
        unknowns,
        values: Vec::new(),
    };
    let mut reconstructor = Reconstructor::new();
    let mut residues = vec![F::ZERO; unknowns];
    let mut next = vec![F::ZERO; unknowns];
    let mut work = Vec::with_capacity(unknowns);
    for step in 1..=schedule.last {
        options.spend(cost)?;
        residuals.reduce(&mut residues);
        let advanced = factor
            .solve(side, &residues, &mut work, &mut next)
            .and_then(|()| residuals.advance(matrix, &next));
        // Not reached with a correct factorization; elimination does not depend on it.
        if advanced.is_none() {
            return Ok(None);
        }
        digits.values.extend_from_slice(&next);

        let candidate = if residuals.is_zero() {
            Some(reconstructor.integers(&digits, options)?)
        } else if schedule.is_due(step) {
            reconstructor.fractions(&digits, schedule.hint(step), options)?
        } else {
            None
        };
        if let Some(solution) = candidate.filter(|solution| matrix.maps_to(solution, constants)) {
            return Ok(Some(solution));
        }
    }
    Ok(None)
}

/// Decides after which steps to attempt a reconstruction.
struct Schedule<'a> {
    /// Step after which the solution is determined, or the cap on steps.
    last: usize,
    /// The guessed denominator and its length in digits.
    guess: Option<(&'a BigInt, usize)>,
}

impl<'a> Schedule<'a> {
    fn new(last: usize, problem: &Problem<'a>) -> Self {
        let digits = |bits: u64| usize::try_from(bits / u64::from(DIGIT_BITS - 1)).ok();
        let guess = problem
            .hint
            // A denominator of one says nothing about the other system.
            .filter(|hint| hint.bits() > 1)
            .and_then(|hint| Some((hint, digits(hint.bits())? + 1)));
        Self { last, guess }
    }

    /// The hint to use after `step`, if the digits outgrow it.
    ///
    /// The last attempt goes without, because the step bound assumes an even split of the modulus.
    fn hint(&self, step: usize) -> Option<Hint<'a>> {
        let (denominator, length) = self.guess.filter(|_| step < self.last)?;
        let margin = step.checked_sub(length).filter(|&margin| margin > 0)?;
        Some(Hint {
            denominator,
            margin,
        })
    }

    /// Whether to attempt a reconstruction after `step`. With a guess, attempts wait until the
    /// digits outgrow it and then double their distance.
    fn is_due(&self, step: usize) -> bool {
        if step == self.last {
            return true;
        }
        match self.guess {
            Some(_) => self
                .hint(step)
                .is_some_and(|hint| hint.margin.is_power_of_two()),
            None => is_checkpoint(step),
        }
    }
}

/// Whether `step` is a checkpoint without a hint: every step up to four, then two per doubling up
/// to 512 steps, then eight. Failed attempts are cheap next to many superfluous steps.
fn is_checkpoint(step: usize) -> bool {
    if step <= 4 {
        return true;
    }
    let base = 1_usize << (step - 1).ilog2();
    let stride = if base <= 256 { base / 2 } else { base / 8 };
    (step - base).is_multiple_of(stride)
}
