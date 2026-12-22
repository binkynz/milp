//! Checked slice access and dense vector kernels shared by the interior-point modules.

use crate::session;

#[inline]
pub(super) fn at<T: Copy>(
    values: &[T],
    index: usize,
    site: &'static str,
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
    site: &'static str,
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
    site: &'static str,
) -> Result<&'a [T], session::InvariantError> {
    values
        .get(begin..end)
        .ok_or(session::InvariantError { at: site })
}

pub(super) fn narrow(value: usize, site: &'static str) -> Result<u32, session::InvariantError> {
    u32::try_from(value).map_err(|_| session::InvariantError { at: site })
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
    fn checked_access_reports_the_site_instead_of_a_default() {
        let values = [1.0, -3.0];

        assert_eq!(kernel::at(&values, 1, "site"), Ok(-3.0));
        assert_eq!(kernel::at(&values, 2, "site").unwrap_err().at(), "site");
        assert_eq!(
            kernel::span(&values, 1, 3, "span").unwrap_err().at(),
            "span"
        );
        assert_eq!(kernel::largest(&values), 3.0);
        assert_eq!(kernel::dot(&values, &values), 10.0);
    }
}
