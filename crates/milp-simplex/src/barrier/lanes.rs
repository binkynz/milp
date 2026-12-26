//! Vectors of several systems solved side by side, entry by entry.
//!
//! The factor and the matrix of a large model do not fit in the cache, so solving two systems in
//! one pass over them takes much less than twice the time of one. Every lane goes through the very
//! operations it would go through on its own, in the same order.

use super::{dense, kernel};
use crate::session;

const SITE: &&str = &"barrier::lanes";

/// One entry of every system.
pub(super) type Lanes<const N: usize> = [f64; N];

#[inline]
pub(super) fn scaled<const N: usize>(entry: Lanes<N>, by: f64) -> Lanes<N> {
    entry.map(|entry| entry * by)
}

#[inline]
pub(super) fn zipped<const N: usize>(
    mut left: Lanes<N>,
    right: Lanes<N>,
    each: impl Fn(f64, f64) -> f64,
) -> Lanes<N> {
    for (left, right) in left.iter_mut().zip(right) {
        *left = each(*left, right);
    }
    left
}

#[inline]
pub(super) fn plus<const N: usize>(left: Lanes<N>, right: Lanes<N>) -> Lanes<N> {
    zipped(left, right, |left, right| left + right)
}

#[inline]
pub(super) fn minus<const N: usize>(left: Lanes<N>, right: Lanes<N>) -> Lanes<N> {
    zipped(left, right, |left, right| left - right)
}

/// Entry `at` of every vector.
#[inline]
pub(super) fn across<const N: usize>(
    vectors: &[&[f64]; N],
    at: usize,
) -> Result<Lanes<N>, session::InvariantError> {
    let mut entry = [0.0; N];
    for (own, vector) in entry.iter_mut().zip(vectors) {
        *own = kernel::at(vector, at, SITE)?;
    }
    Ok(entry)
}

/// The vector in lane `lane`.
pub(super) fn lane<const N: usize>(
    entries: &[Lanes<N>],
    lane: usize,
) -> impl Iterator<Item = f64> + Clone + '_ {
    entries
        .iter()
        .filter_map(move |entry| entry.get(lane))
        .copied()
}

/// Inner product of every lane with its other half.
pub(super) fn dots<const N: usize>(left: &[Lanes<N>], right: &[Lanes<N>]) -> Lanes<N> {
    std::array::from_fn(|at| {
        lane(left, at)
            .zip(lane(right, at))
            .map(|(a, b)| a * b)
            .sum()
    })
}

/// Subtracts from every lane of `into` the sum of at most [`dense::WIDTH`] `sources` with the weights of
/// that lane, as [`dense::subtract`] does for one.
pub(super) fn subtract<const N: usize>(
    into: &mut [Lanes<N>],
    sources: &[(&[f64], Lanes<N>)],
) -> Result<(), session::InvariantError> {
    let refused = session::InvariantError { at: SITE };
    let length = into.len();
    if sources.len() > dense::WIDTH || sources.iter().any(|(values, _)| values.len() != length) {
        return Err(refused);
    }
    if N == 1 {
        let mut single: [dense::Weighted<'_>; dense::WIDTH] = [(&[], 0.0); dense::WIDTH];
        for (single, (values, weight)) in single.iter_mut().zip(sources) {
            *single = (values, *weight.first().ok_or(refused)?);
        }
        let single = kernel::span(&single, 0, sources.len(), SITE)?;
        return dense::subtract(into.as_flattened_mut(), single, 0, false);
    }

    // Missing columns repeat the first one with weight zero, as they do there.
    let first = sources.first().ok_or(refused)?.0;
    let mut taken = [(first, [0.0; N]); dense::WIDTH];
    for (taken, source) in taken.iter_mut().zip(sources) {
        *taken = *source;
    }
    let [(a, by_a), (b, by_b), (c, by_c), (d, by_d), rest @ ..] = taken;
    let left = a.iter().zip(b).zip(c.iter().zip(d));
    let four = |((a, b), (c, d)): ((&f64, &f64), (&f64, &f64))| {
        plus(
            plus(scaled(by_a, *a), scaled(by_b, *b)),
            plus(scaled(by_c, *c), scaled(by_d, *d)),
        )
    };
    if sources.len() <= dense::WIDTH / 2 {
        for (entry, left) in into.iter_mut().zip(left) {
            *entry = minus(*entry, four(left));
        }
        return Ok(());
    }
    let [(e, by_e), (f, by_f), (g, by_g), (h, by_h)] = rest;
    let right = e.iter().zip(f).zip(g.iter().zip(h));
    for (entry, (left, ((e, f), (g, h)))) in into.iter_mut().zip(left.zip(right)) {
        let right = plus(
            plus(scaled(by_e, *e), scaled(by_f, *f)),
            plus(scaled(by_g, *g), scaled(by_h, *h)),
        );
        *entry = minus(*entry, plus(four(left), right));
    }
    Ok(())
}

/// Inner product of `left` with every lane of `right`, each summed as [`dense::dot`] sums one.
pub(super) fn dot<const N: usize>(left: &[f64], right: &[Lanes<N>]) -> Lanes<N> {
    debug_assert_eq!(left.len(), right.len());
    if N == 1 {
        return [dense::dot(left, right.as_flattened()); N];
    }
    let (heads, tail) = left.as_chunks::<{ dense::WIDTH }>();
    let (others, rest) = right.as_chunks::<{ dense::WIDTH }>();
    let mut parts = [[0.0; N]; dense::WIDTH];
    for (left, right) in heads.iter().zip(others) {
        for (part, (a, b)) in parts.iter_mut().zip(left.iter().zip(right)) {
            for (part, b) in part.iter_mut().zip(b) {
                *part += a * b;
            }
        }
    }
    let mut whole = [0.0; N];
    for (at, whole) in whole.iter_mut().enumerate() {
        let rest = tail.iter().zip(lane(rest, at));
        *whole = lane(&parts, at).sum::<f64>() + rest.map(|(a, b)| a * b).sum::<f64>();
    }
    whole
}

#[cfg(test)]
mod tests {
    use crate::barrier::{dense, lanes};

    // Values whose sums depend on the order they are taken in.
    fn column(length: usize, seed: usize) -> Vec<f64> {
        (0..length)
            .map(|at| ((at * 37 + seed * 101) % 89) as f64 / 7.0 - 5.0)
            .collect()
    }

    fn side_by_side(left: &[f64], right: &[f64]) -> Vec<lanes::Lanes<2>> {
        left.iter().zip(right).map(|(&a, &b)| [a, b]).collect()
    }

    fn bits(values: impl Iterator<Item = f64>) -> Vec<u64> {
        values.map(f64::to_bits).collect()
    }

    #[test]
    fn every_lane_gets_what_it_would_get_alone_to_the_bit() {
        for length in 0..=3 * dense::WIDTH + 1 {
            let (left, right) = (column(length, 1), column(length, 2));
            let both = side_by_side(&left, &right);
            for count in 1..=dense::WIDTH {
                let columns: Vec<Vec<f64>> = (0..count).map(|at| column(length, at + 3)).collect();
                let weights = side_by_side(&column(count, 50), &column(count, 60));
                let sources: Vec<(&[f64], lanes::Lanes<2>)> = columns
                    .iter()
                    .zip(&weights)
                    .map(|(column, &weights)| (column.as_slice(), weights))
                    .collect();
                let mut together = both.clone();
                lanes::subtract(&mut together, &sources).unwrap();
                for (at, own) in [&left, &right].into_iter().enumerate() {
                    let sources: Vec<dense::Weighted<'_>> = columns
                        .iter()
                        .zip(lanes::lane(&weights, at))
                        .map(|(column, weight)| (column.as_slice(), weight))
                        .collect();
                    let mut alone = own.clone();
                    dense::subtract(&mut alone, &sources, 0, false).unwrap();

                    let found = bits(lanes::lane(&together, at));
                    assert_eq!(
                        found,
                        bits(alone.into_iter()),
                        "{count} columns of {length}"
                    );
                }
            }

            let with = column(length, 9);
            let alone = [dense::dot(&with, &left), dense::dot(&with, &right)];
            let together = lanes::dot(&with, &both);
            assert_eq!(
                bits(together.into_iter()),
                bits(alone.into_iter()),
                "{length}"
            );
        }
    }

    #[test]
    fn too_many_sources_and_sources_of_another_length_are_refused() {
        let column = [1.0, 2.0].as_slice();
        let mut into = [[0.0; 2]; 2];

        assert!(lanes::subtract(&mut into, &[(column, [1.0; 2]); dense::WIDTH + 1]).is_err());
        assert!(lanes::subtract(&mut into[..1], &[(column, [1.0; 2])]).is_err());
        assert!(lanes::subtract(&mut into, &[]).is_err());
    }
}
