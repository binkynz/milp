//! Checked slice access and dense vector kernels shared by the interior-point modules.

use milp_core::clock;

use crate::session;

#[inline]
pub(super) fn at<T: Copy>(
    values: &[T],
    index: usize,
    site: &'static &'static str,
) -> Result<T, session::InvariantError> {
    values
        .get(index)
        .copied()
        .ok_or(session::InvariantError { at: site })
}

#[inline]
pub(super) fn at_mut<'a, T>(
    values: &'a mut [T],
    index: usize,
    site: &'static &'static str,
) -> Result<&'a mut T, session::InvariantError> {
    values
        .get_mut(index)
        .ok_or(session::InvariantError { at: site })
}

#[inline]
pub(super) fn span<'a, T>(
    values: &'a [T],
    begin: usize,
    end: usize,
    site: &'static &'static str,
) -> Result<&'a [T], session::InvariantError> {
    values
        .get(begin..end)
        .ok_or(session::InvariantError { at: site })
}

pub(super) fn narrow(
    value: usize,
    site: &'static &'static str,
) -> Result<u32, session::InvariantError> {
    u32::try_from(value).map_err(|_| session::InvariantError { at: site })
}

/// Kinds of counted work, by what they cost next to one step of the simplex engine's factor.
///
/// The prices are fitted to running times, so that a tick lasts as long here as in a simplex solve
/// whichever kind dominates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    /// A row of a pass over dense columns.
    Factor,
    /// Substitution through the factor.
    Solve,
    /// A pass over the sparse matrix.
    Pass,
    /// Reading along the lists of a graph.
    Walk,
    /// Index chasing and allocation before the first factorization.
    Setup,
}

impl Step {
    /// Charged operations for `count` steps, rounded up.
    pub(super) fn price(self, count: u64) -> u64 {
        let eighths = match self {
            Step::Factor => 5,
            Step::Solve => 3,
            Step::Pass => 8,
            Step::Walk => 6,
            Step::Setup => 30,
        };
        count.saturating_mul(eighths).div_ceil(8)
    }

    pub(super) fn charge(self, clock: &mut clock::DetClock, count: u64) {
        clock.record(clock::CounterFamily::Factorisation, self.price(count));
    }
}

pub(super) fn ops(length: usize) -> u64 {
    u64::try_from(length).unwrap_or(u64::MAX)
}

pub(super) fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

#[inline]
pub(super) fn max_norm(left: f64, right: f64) -> f64 {
    if !left.is_finite() || !right.is_finite() {
        f64::NAN
    } else {
        left.max(right)
    }
}

pub(super) fn largest(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(0.0, |norm, value| max_norm(value.abs(), norm))
}

#[cfg(test)]
mod tests {
    use crate::barrier::kernel;

    #[test]
    fn a_step_costs_something_and_more_steps_never_cost_less() {
        for step in [
            kernel::Step::Factor,
            kernel::Step::Solve,
            kernel::Step::Pass,
            kernel::Step::Walk,
            kernel::Step::Setup,
        ] {
            assert_eq!(step.price(0), 0);
            assert!(step.price(1) >= 1);
            for count in 1..64 {
                assert!(step.price(count + 1) >= step.price(count));
            }
            assert!(step.price(u64::MAX) >= u64::MAX / 8);
        }
        assert_eq!(kernel::Step::Factor.price(80), 50);
        assert_eq!(kernel::Step::Setup.price(80), 300);
    }

    #[test]
    fn checked_access_reports_the_site_instead_of_a_default() {
        let values = [1.0, -3.0];

        assert_eq!(kernel::at(&values, 1, &"site"), Ok(-3.0));
        assert_eq!(kernel::at(&values, 2, &"site").unwrap_err().at(), "site");
        assert_eq!(
            kernel::span(&values, 1, 3, &"span").unwrap_err().at(),
            "span"
        );
        assert_eq!(kernel::largest(&values), 3.0);
        assert_eq!(kernel::dot(&values, &values), 10.0);
    }
}
