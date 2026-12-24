//! Dense kernels shared by the panels of the factor and the substitutions through it.
//!
//! Every update is a pass of [`WIDTH`] source columns over one contiguous target, so a row of the
//! target is loaded and stored once per pass.

use super::kernel;
use crate::session;

const SITE: &&str = &"barrier::dense";

/// Source columns taken in one pass.
pub(super) const WIDTH: usize = 8;

/// A source column with its weight.
pub(super) type Weighted<'a> = (&'a [f64], f64);

// Rows a pass could have covered in the time it takes to begin.
const START: u64 = 40;

/// Steps of subtracting `columns` source columns from `targets` targets that cover `rows` rows in
/// all. Work is counted by pass, not by column in it.
pub(super) fn steps(columns: usize, targets: u64, rows: u64) -> u64 {
    let pass = rows.saturating_add(START.saturating_mul(targets));

    kernel::ops(columns.div_ceil(WIDTH)).saturating_mul(pass)
}

/// Charged operations of a factorization that makes `operations` multiply-adds, at the least.
pub(super) fn least_price(operations: u64) -> u64 {
    kernel::Step::Factor.price(operations / kernel::ops(WIDTH))
}

/// Steps of eliminating `width` columns that share `below` further rows, and of subtracting their
/// products from every column those rows name.
pub(super) fn elimination_steps(width: usize, below: usize) -> u64 {
    let (columns, rows) = (kernel::ops(width), kernel::ops(below));
    let own = (0..width).fold(0_u64, |total, at| {
        let height = columns.saturating_add(rows).saturating_sub(kernel::ops(at));

        total
            .saturating_add(steps(at, 1, height))
            .saturating_add(height)
    });
    let pairs = rows.saturating_mul(rows.saturating_add(1)) / 2;

    own.saturating_add(steps(width, rows, pairs))
}

/// Subtracts from `into` the weighted sum of `sources`, each read from its own entry `from` on.
///
/// The weight of a source is multiplied by that very entry when `leading` is set, which makes the
/// result one column of `L D Lᵀ`.
pub(super) fn subtract(
    into: &mut [f64],
    sources: &[Weighted<'_>],
    from: usize,
    leading: bool,
) -> Result<(), session::InvariantError> {
    for group in sources.chunks(WIDTH) {
        if group.len() > WIDTH / 2 {
            pass(into, tails(group, from, leading, into.len())?);
        } else {
            half(into, tails(group, from, leading, into.len())?);
        }
    }
    Ok(())
}

// The sources of one pass from entry `from` on, each `length` long. Missing columns of a short
// group reuse its first one with weight zero. That is no more than zero unless the first column
// is not finite, and then its own term has spoilt the same entries already.
#[inline]
fn tails<'a, const COUNT: usize>(
    group: &[Weighted<'a>],
    from: usize,
    leading: bool,
    length: usize,
) -> Result<[Weighted<'a>; COUNT], session::InvariantError> {
    let refused = session::InvariantError { at: SITE };
    let mut taken = [(&[][..], 0.0); COUNT];
    let first = group.first().ok_or(refused)?.0.get(from..).ok_or(refused)?;
    if first.len() != length {
        return Err(refused);
    }
    let mut group = group.iter();
    for source in &mut taken {
        *source = match group.next() {
            Some(&(values, weight)) => {
                let values = values.get(from..).ok_or(refused)?;
                if values.len() != length {
                    return Err(refused);
                }
                match values.first() {
                    Some(own) if leading => (values, weight * own),
                    _ => (values, weight),
                }
            }
            None => (first, 0.0),
        };
    }
    Ok(taken)
}

fn pass(into: &mut [f64], sources: [Weighted<'_>; WIDTH]) {
    let [(a, by_a), (b, by_b), (c, by_c), (d, by_d), rest @ ..] = sources;
    let [(e, by_e), (f, by_f), (g, by_g), (h, by_h)] = rest;
    let left = a.iter().zip(b).zip(c.iter().zip(d));
    let right = e.iter().zip(f).zip(g.iter().zip(h));
    for (entry, (((a, b), (c, d)), ((e, f), (g, h)))) in into.iter_mut().zip(left.zip(right)) {
        *entry -= ((by_a * a + by_b * b) + (by_c * c + by_d * d))
            + ((by_e * e + by_f * f) + (by_g * g + by_h * h));
    }
}

fn half(into: &mut [f64], sources: [Weighted<'_>; WIDTH / 2]) {
    let [(a, by_a), (b, by_b), (c, by_c), (d, by_d)] = sources;
    let sources = a.iter().zip(b).zip(c.iter().zip(d));
    for (entry, ((a, b), (c, d))) in into.iter_mut().zip(sources) {
        *entry -= (by_a * a + by_b * b) + (by_c * c + by_d * d);
    }
}

/// Inner product summed in [`WIDTH`] interleaved lanes.
pub(super) fn dot(left: &[f64], right: &[f64]) -> f64 {
    debug_assert_eq!(left.len(), right.len());
    let (heads, tail) = left.as_chunks::<WIDTH>();
    let (others, rest) = right.as_chunks::<WIDTH>();
    let mut lanes = [0.0; WIDTH];
    for (left, right) in heads.iter().zip(others) {
        for (lane, (a, b)) in lanes.iter_mut().zip(left.iter().zip(right)) {
            *lane += a * b;
        }
    }
    lanes.iter().sum::<f64>() + kernel::dot(tail, rest)
}

#[cfg(test)]
mod tests {
    use crate::barrier::dense;

    fn columns(count: usize, height: usize) -> Vec<Vec<f64>> {
        (0..count)
            .map(|column| {
                (0..height)
                    .map(|row| f64::from(((7 * column + 3 * row) % 11) as u32) - 5.0)
                    .collect()
            })
            .collect()
    }

    // Small integers, so every order of summation gives the same value.
    #[test]
    fn a_pass_matches_one_column_at_a_time_for_every_count_and_length() {
        for count in 1..=2 * dense::WIDTH + 1 {
            for height in [1, 2, 7, 8, 9, 20] {
                let columns = columns(count, height);
                let sources: Vec<dense::Weighted<'_>> = (1_u32..)
                    .zip(&columns)
                    .map(|(by, column)| (column.as_slice(), f64::from(by)))
                    .collect();
                for from in [0, height - 1] {
                    for leading in [false, true] {
                        let mut expected = vec![100.0; height - from];
                        for &(column, by) in &sources {
                            let tail = column.get(from..).unwrap();
                            let scale = by * if leading { *tail.first().unwrap() } else { 1.0 };
                            for (entry, value) in expected.iter_mut().zip(tail) {
                                *entry -= scale * value;
                            }
                        }
                        let mut into = vec![100.0; height - from];
                        dense::subtract(&mut into, &sources, from, leading).unwrap();

                        assert_eq!(into, expected, "{count} columns from {from} of {height}");
                    }
                }
            }
        }
    }

    #[test]
    fn steps_grow_with_every_dimension_and_never_wrap() {
        for (width, below) in [(1, 0), (1, 5), (8, 40), (9, 40), (64, 3_000)] {
            let steps = dense::elimination_steps(width, below);

            assert!(steps < dense::elimination_steps(width + 1, below));
            assert!(steps < dense::elimination_steps(width, below + 1));
            // At best a pass does the work of all its columns at once.
            assert!(steps * dense::WIDTH as u64 >= (width * below * (below + 1) / 2) as u64);
        }
    }

    #[test]
    fn steps_too_many_to_count_saturate() {
        assert_eq!(dense::steps(usize::MAX, u64::MAX, u64::MAX), u64::MAX);
        assert_eq!(dense::elimination_steps(9, usize::MAX), u64::MAX);
    }

    // What fills up a short pass must neither hide such an entry nor spread it to other rows.
    #[test]
    fn an_entry_that_is_not_finite_spoils_its_own_row_and_no_other() {
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for count in 1..=dense::WIDTH {
                for at in 0..count {
                    let mut columns = columns(count, 3);
                    *columns.get_mut(at).unwrap().get_mut(1).unwrap() = bad;
                    let sources: Vec<dense::Weighted<'_>> = columns
                        .iter()
                        .map(|column| (column.as_slice(), 0.5))
                        .collect();
                    let mut into = [1.0; 3];
                    dense::subtract(&mut into, &sources, 0, false).unwrap();

                    assert_eq!(into.map(f64::is_finite), [true, false, true]);
                }
            }
        }
    }

    #[test]
    fn a_source_of_another_length_is_refused() {
        let column = [1.0, 2.0];

        assert!(dense::subtract(&mut [0.0; 3], &[(&column, 1.0)], 0, false).is_err());
        assert!(dense::subtract(&mut [0.0; 3], &[(&column, 1.0)], 3, false).is_err());
    }

    #[test]
    fn the_inner_product_counts_every_entry_once() {
        for length in 0..=3 * dense::WIDTH {
            let left: Vec<f64> = (0..length).map(|at| at as f64).collect();
            let right = vec![2.0; length];

            assert_eq!(
                dense::dot(&left, &right),
                (length * length.saturating_sub(1)) as f64
            );
        }
    }
}
