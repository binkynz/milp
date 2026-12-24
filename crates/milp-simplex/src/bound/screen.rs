//! Hadamard determinant bound and prime-modulus contradiction screening for exact kernels.
//!
//! # References
//!
//! - Jacques Hadamard (1893). Résolution d'une question relative aux déterminants. Bulletin des Sciences Mathématiques 17:240-246.

use milp_exact::integer;

use crate::bound::effort;
use crate::session;

// An upper bound on a product of squared norms, mantissa · 2^exponent, each factor rounded up to
// its leading 64 bits, so the bound is decided in integers alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Hadamard {
    mantissa: u64,
    exponent: u32,
}

impl Hadamard {
    pub(super) const ONE: Hadamard = Hadamard {
        mantissa: 1,
        exponent: 0,
    };

    // Whether entries of at most `length` bits leave every row's product inside the range
    // `admits_indexed` allows, its rounding included, with no entry read.
    pub(super) fn admits_lengths<I: integer::Integer>(
        length: u32,
        row_count: usize,
        width: usize,
    ) -> bool {
        // A row's squared norm is at most width · 2^(2 · length), and each factor's rounding
        // adds less than a bit.
        let row = u64::from(length)
            .saturating_mul(2)
            .saturating_add(u64::from(usize::BITS - width.leading_zeros()))
            .saturating_add(1);
        effort::Effort::count(row_count).saturating_mul(row) <= u64::from(I::BITS.saturating_sub(3))
    }

    // `lift` reads a matrix entry as I.
    pub(super) fn admits_indexed<T, I: integer::Integer>(
        (matrix, lift): (&[T], impl Fn(&T) -> I),
        nz_bits: &[u64],
        (row_count, width, words): (usize, usize, usize),
    ) -> bool {
        if width == 0 {
            return false;
        }
        let mut row_sums: Vec<Option<I>> = vec![Some(I::ZERO); row_count];
        let mut col_sums: Vec<Option<I>> = vec![Some(I::ZERO); width];
        let mut rows_ok = true;
        let mut cols_ok = true;
        for (r, (line, bits)) in matrix.chunks(width).zip(nz_bits.chunks(words)).enumerate() {
            for (word_idx, &word) in bits.iter().enumerate() {
                let mut mask = word;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let col = word_idx * 64 + bit;
                    let Some(entry) = line.get(col).map(&lift) else {
                        return false;
                    };
                    let Some(sq) = entry.checked_mul(&entry) else {
                        return false;
                    };
                    if rows_ok && let Some(slot) = row_sums.get_mut(r) {
                        *slot = slot.and_then(|sum| sum.checked_add(&sq));
                        if slot.is_none() {
                            rows_ok = false;
                        }
                    }
                    if cols_ok && let Some(slot) = col_sums.get_mut(col) {
                        *slot = slot.and_then(|sum| sum.checked_add(&sq));
                        if slot.is_none() {
                            cols_ok = false;
                        }
                    }
                    if !rows_ok && !cols_ok {
                        return false;
                    }
                }
            }
        }
        let rows = if rows_ok {
            row_sums.iter().try_fold(Hadamard::ONE, |product, sum| {
                product.times(Hadamard::from_sum(&(*sum)?)?)
            })
        } else {
            None
        };
        let columns = if cols_ok {
            col_sums.iter().try_fold(Hadamard::ONE, |product, sum| {
                product.times(Hadamard::from_sum(&(*sum)?)?)
            })
        } else {
            None
        };

        let limit = I::BITS.saturating_sub(3);
        [rows, columns]
            .into_iter()
            .flatten()
            .any(|product| product.bits() <= limit)
    }

    fn from_sum<I: integer::Integer>(sum: &I) -> Option<Hadamard> {
        if *sum == I::ZERO {
            return Some(Hadamard::ONE);
        }
        let exponent = sum.bit_length().saturating_sub(64);
        let leading = u64::try_from(sum.floor_shr(exponent).to_i128()?).ok()?;
        let rounded = u128::from(leading) + u128::from(sum.trailing_zeros() < exponent);
        Hadamard::normalized(rounded, exponent)
    }

    pub(super) fn times(self, other: Hadamard) -> Option<Hadamard> {
        Hadamard::normalized(
            u128::from(self.mantissa) * u128::from(other.mantissa),
            self.exponent.checked_add(other.exponent)?,
        )
    }

    // value · 2^exponent with value brought to 64 bits, rounded up.
    fn normalized(value: u128, exponent: u32) -> Option<Hadamard> {
        let excess = (128 - value.leading_zeros()).saturating_sub(64);
        let kept = value >> excess;
        let dropped = value & ((1_u128 << excess) - 1);
        let rounded = kept + u128::from(dropped != 0);
        let exponent = exponent.checked_add(excess)?;
        match u64::try_from(rounded) {
            Ok(mantissa) => Some(Hadamard { mantissa, exponent }),
            // 2^64 itself.
            Err(_) => Some(Hadamard {
                mantissa: 1 << 63,
                exponent: exponent.checked_add(1)?,
            }),
        }
    }

    // The least k with the bound at most 2^k.
    pub(super) fn bits(self) -> u32 {
        let mantissa = 64 - self.mantissa.saturating_sub(1).leading_zeros();
        self.exponent.saturating_add(mantissa)
    }
}

// The rank of an integer matrix modulo the prime 2^61 − 1, by Gaussian elimination in u64.
#[derive(Clone, Copy, Debug)]
pub(super) struct Residue;

impl Residue {
    pub(super) const PRIME: u64 = integer::MERSENNE_61;

    const MISSING: session::InvariantError = session::InvariantError {
        at: &"screen::residue entry",
    };

    // `lift` reads a matrix entry as I.
    pub(super) fn contradicts_indexed<T, I: integer::Integer>(
        (matrix, lift): (&[T], impl Fn(&T) -> I),
        nz_bits: &[u64],
        (row_count, width, words): (usize, usize, usize),
        effort: &mut effort::Effort,
    ) -> Result<bool, session::InvariantError> {
        if width == 0 || row_count < width {
            return Ok(false);
        }
        effort.integer::<I>(effort::Effort::count(matrix.len()));
        let mut rows: Vec<Vec<u64>> = vec![vec![0_u64; width]; row_count];
        for ((line, bits), out) in matrix
            .chunks(width)
            .zip(nz_bits.chunks(words))
            .zip(&mut rows)
        {
            for (word_idx, &word) in bits.iter().enumerate() {
                let mut mask = word;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let col = word_idx * 64 + bit;
                    let entry = line.get(col).ok_or(Residue::MISSING)?;
                    *out.get_mut(col).ok_or(Residue::MISSING)? =
                        lift(entry).residue(Residue::PRIME);
                }
            }
        }
        Residue::independent(&mut rows, width, effort)
    }

    // Whether each of the `width` columns finds a pivot row of its own.
    fn independent(
        rows: &mut [Vec<u64>],
        width: usize,
        effort: &mut effort::Effort,
    ) -> Result<bool, session::InvariantError> {
        let mut lead_nz: Vec<(usize, u64)> = Vec::with_capacity(width);
        for column in 0..width {
            let mut found = None;
            for (row, line) in rows.iter().enumerate().skip(column) {
                let entry = *line.get(column).ok_or(Residue::MISSING)?;
                if entry != 0 {
                    found = Some((row, entry));
                    break;
                }
            }
            let Some((found, pivot)) = found else {
                return Ok(false);
            };
            rows.swap(column, found);
            let (above, below) = rows.split_at_mut(column + 1);
            let lead = above.last().ok_or(Residue::MISSING)?;
            lead_nz.clear();
            for (col, &val) in lead.iter().enumerate().skip(column) {
                if val != 0 {
                    lead_nz.push((col, val));
                }
            }
            let inverse = Residue::inverse(pivot)?;
            for line in below {
                let entry = *line.get(column).ok_or(Residue::MISSING)?;
                let factor = Residue::product(entry, inverse);
                if factor == 0 {
                    continue;
                }
                effort.scanned(effort::Effort::count(width));
                for &(col, above) in &lead_nz {
                    let entry = line.get_mut(col).ok_or(Residue::MISSING)?;
                    let less = Residue::product(factor, above);
                    *entry = Residue::sub_mod(*entry, less);
                }
            }
        }
        Ok(true)
    }

    #[inline]
    fn sub_mod(a: u64, b: u64) -> u64 {
        if a >= b {
            a - b
        } else {
            Residue::PRIME - (b - a)
        }
    }

    #[inline]
    fn product(a: u64, b: u64) -> u64 {
        integer::mul_mod_mersenne(a, b)
    }

    // By Fermat's little theorem; zero has none.
    fn inverse(value: u64) -> Result<u64, session::InvariantError> {
        if value == 0 {
            return Err(session::InvariantError {
                at: &"screen::residue pivot",
            });
        }
        Ok(Residue::power(value, Residue::PRIME - 2))
    }

    fn power(base: u64, exponent: u64) -> u64 {
        let mut result = 1;
        let mut square = base;
        let mut rest = exponent;
        while rest > 0 {
            if rest & 1 == 1 {
                result = Residue::product(result, square);
            }
            square = Residue::product(square, square);
            rest >>= 1;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use milp_exact::{integer, wide};

    use crate::bound::effort;

    fn nz_bitmap<I: integer::Integer>(
        matrix: &[I],
        width: usize,
    ) -> Option<(usize, usize, Vec<u64>)> {
        if width == 0 {
            return None;
        }
        let row_count = matrix.len() / width;
        let words = width.div_ceil(64);
        let mut nz_bits = vec![0_u64; row_count * words];
        for (line, bits) in matrix.chunks(width).zip(nz_bits.chunks_mut(words)) {
            for (col, entry) in line.iter().enumerate() {
                if *entry != I::ZERO
                    && let Some(slot) = bits.get_mut(col / 64)
                {
                    *slot |= 1_u64 << (col % 64);
                }
            }
        }
        Some((row_count, words, nz_bits))
    }

    impl super::Hadamard {
        pub(crate) fn admits<I: integer::Integer>(matrix: &[I], width: usize) -> bool {
            let Some((row_count, words, nz_bits)) = nz_bitmap(matrix, width) else {
                return false;
            };
            super::Hadamard::admits_indexed(
                (matrix, |&entry: &I| entry),
                &nz_bits,
                (row_count, width, words),
            )
        }

        pub(crate) fn square<'a, I: integer::Integer + 'a>(
            entries: impl Iterator<Item = &'a I>,
        ) -> Option<super::Hadamard> {
            let mut sum = I::ZERO;
            for entry in entries {
                sum = sum.checked_add(&entry.checked_mul(entry)?)?;
            }
            super::Hadamard::from_sum(&sum)
        }
    }

    impl super::Residue {
        pub(crate) fn contradicts<I: integer::Integer>(
            matrix: &[I],
            width: usize,
            effort: &mut effort::Effort,
        ) -> bool {
            let Some((row_count, words, nz_bits)) = nz_bitmap(matrix, width) else {
                return false;
            };
            super::Residue::contradicts_indexed(
                (matrix, |&entry: &I| entry),
                &nz_bits,
                (row_count, width, words),
                effort,
            )
            .unwrap()
        }
    }

    #[test]
    fn a_nonzero_outside_the_matrix_is_an_invariant_error() {
        let effort = &mut effort::Effort::default();
        let mut screen = |nz_bits: [u64; 2]| {
            let matrix = [1_i64, 2, 3, 4];
            super::Residue::contradicts_indexed(
                (&matrix[..], |&entry: &i64| {
                    wide::Wide::from_i128(i128::from(entry))
                }),
                &nz_bits,
                (2, 2, 1),
                effort,
            )
        };

        assert_eq!(screen([0b11, 0b11]), Ok(true));
        assert_eq!(screen([0b11, 0b111]), Err(super::Residue::MISSING));
    }

    #[test]
    fn a_ragged_row_or_a_zero_pivot_is_an_invariant_error() {
        let effort = &mut effort::Effort::default();
        let mut independent =
            |mut rows: Vec<Vec<u64>>| super::Residue::independent(&mut rows, 2, effort);

        assert_eq!(independent(vec![vec![1, 2], vec![3, 4]]), Ok(true));
        assert_eq!(independent(vec![vec![1, 2], vec![2, 4]]), Ok(false));
        for ragged in [
            vec![vec![1, 2], vec![]],
            vec![vec![1, 2], vec![3]],
            vec![vec![0], vec![3, 4]],
        ] {
            assert_eq!(independent(ragged), Err(super::Residue::MISSING));
        }

        assert_eq!(super::Residue::inverse(1), Ok(1));
        assert!(super::Residue::inverse(0).is_err());
    }
}
