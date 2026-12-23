//! Eliminate an exact kernel in `i128` while its minors fit, because most kernels' entries stay far below the width their caller asks for and a matrix of machine integers stays in cache.

use milp_exact::integer;

use crate::bound::{effort, kernel};

// The kernel's matrix in i128, with what keeps every step inside it. A step starts only when no
// product it takes can pass 2^125, read from the lengths alone, so a step runs whole or not at
// all, and a system that outgrows i128 is handed over between two steps with nothing redone.
#[derive(Clone, Debug)]
pub(super) struct Cells {
    matrix: Vec<i128>,
    // Per row, a bit length none of its entries' magnitudes passes.
    lengths: Vec<u32>,
    previous: i128,
}

// Whether the elimination went through, or stopped before a step that could leave i128.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum End {
    Finished,
    Outgrown,
}

// A nonzero divisor 2^twos · odd with the odd part's inverse modulo 2^128.
#[derive(Clone, Copy, Debug)]
struct Divisor {
    twos: u32,
    inverse: i128,
    odd_length: u32,
}

impl Cells {
    // The longest product a step may take: a difference of two stays below 2^126.
    const PRODUCT: u32 = 125;

    pub(super) fn new(matrix: Vec<i128>, width: usize) -> Cells {
        let lengths = matrix
            .chunks(width.max(1))
            .map(|line| Cells::length(line.iter().fold(0, |all, entry| all | entry.unsigned_abs())))
            .collect();
        Cells {
            matrix,
            lengths,
            previous: 1,
        }
    }

    pub(super) fn matrix(&self) -> &[i128] {
        &self.matrix
    }

    // The last step's pivot, one before the first.
    pub(super) fn previous(&self) -> i128 {
        self.previous
    }

    // The longest entry's bit length, or more.
    pub(super) fn longest(&self) -> u32 {
        self.lengths.iter().copied().max().unwrap_or(0)
    }

    // The elimination steps from `progress` on, counted as the same steps in I are; none for a
    // contradiction, which is refused as one, a division that is not exact, or `budget`'s stop.
    pub(super) fn eliminate<I: integer::Integer>(
        &mut self,
        shape: kernel::Shape,
        progress: &mut kernel::Progress,
        (effort, budget): (&mut effort::Effort, Option<effort::Budget>),
    ) -> Option<End> {
        let line_work = effort::Effort::count(shape.width);
        while progress.step < shape.rows {
            effort::Budget::halt(budget, effort)?;
            let step = progress.step;
            let split = step.checked_add(1)?;
            let (above, below) = self
                .matrix
                .split_at_mut_checked(split.checked_mul(shape.width)?)?;
            let pivot_line = above.chunks(shape.width).next_back()?;
            let (above_bits, below_bits) = progress
                .nz_bits
                .split_at_mut_checked(split.checked_mul(shape.words)?)?;
            let pivot_bits = above_bits.chunks(shape.words).next_back()?;

            let pivot = pivot_line
                .iter()
                .zip(&progress.used)
                .enumerate()
                .filter(|(_, (entry, used))| **entry != 0 && !**used)
                .min_by_key(|(_, (entry, _))| entry.unsigned_abs())
                .map(|(column, (&entry, _))| (column, entry));
            let Some((column, pivot)) = pivot else {
                effort.integer::<I>(line_work);
                // The row is a combination of the rows before it: consistent only with nothing left.
                if *pivot_line.last()? != 0 {
                    effort.refuse(effort::Refusal::Contradiction);
                    return None;
                }
                progress.step = split;
                continue;
            };

            let same = pivot == self.previous;
            let (pivot_lengths, lengths) = self.lengths.split_at_mut_checked(split)?;
            let pivot_length = *pivot_lengths.last()?;
            for (line, &length) in below.chunks(shape.width).zip(lengths.iter()) {
                let factor = *line.get(column)?;
                let scaled = if factor == 0 && same {
                    0
                } else {
                    Cells::length(pivot.unsigned_abs()).saturating_add(length)
                };
                let taken = Cells::length(factor.unsigned_abs()).saturating_add(pivot_length);
                if scaled > Cells::PRODUCT || (factor != 0 && taken > Cells::PRODUCT) {
                    return Some(End::Outgrown);
                }
            }

            effort.integer::<I>(line_work);
            let divisor = Divisor::new(self.previous)?;
            for ((line, bits), length) in below
                .chunks_mut(shape.width)
                .zip(below_bits.chunks_mut(shape.words))
                .zip(lengths)
            {
                let factor = *line.get(column)?;
                if factor == 0 && same {
                    continue;
                }
                effort.kernel::<I>(line_work);
                let step = Update {
                    pivot,
                    factor,
                    divisor,
                    same,
                };
                let all = step.apply((line, bits), (pivot_line, pivot_bits))?;
                // With the pivot repeated, the entries the pivot row does not reach are unread.
                *length = Cells::length(all).max(if same { *length } else { 0 });
            }
            self.previous = pivot;
            *progress.used.get_mut(column)? = true;
            progress.pivots.push((step, column));
            progress.step = split;
        }
        Some(End::Finished)
    }

    fn length(magnitude: u128) -> u32 {
        u128::BITS - magnitude.leading_zeros()
    }
}

// One row's elimination step, entry ← (pivot · entry − factor · above) / previous.
#[derive(Clone, Copy, Debug)]
struct Update {
    pivot: i128,
    factor: i128,
    divisor: Divisor,
    // The pivot is the previous one, so an entry with nothing above it stays as it is.
    same: bool,
}

impl Update {
    // The union of the new magnitudes' bits; none where a division is not exact. A cell whose
    // bit is unset holds zero, in the pivot row too.
    fn apply(
        self,
        (line, bits): (&mut [i128], &mut [u64]),
        (pivot_line, pivot_bits): (&[i128], &[u64]),
    ) -> Option<u128> {
        let mut all = 0_u128;
        for (((cells, word), above), &above_word) in line
            .chunks_mut(64)
            .zip(bits)
            .zip(pivot_line.chunks(64))
            .zip(pivot_bits)
        {
            let mut mask = match (self.same, self.factor == 0) {
                (true, _) => above_word,
                (false, true) => *word,
                (false, false) => *word | above_word,
            };
            while mask != 0 {
                let bit = mask.trailing_zeros();
                mask &= mask - 1;
                let slot = bit as usize;
                let entry = cells.get_mut(slot)?;
                // Both products and their difference are inside i128 by the step's lengths.
                let product = self
                    .pivot
                    .wrapping_mul(*entry)
                    .wrapping_sub(self.factor.wrapping_mul(*above.get(slot)?));
                let next = self.divisor.exact(product)?;
                *entry = next;
                all |= next.unsigned_abs();
                *word = (*word & !(1_u64 << bit)) | (u64::from(next != 0) << bit);
            }
        }
        Some(all)
    }
}

impl Divisor {
    fn new(divisor: i128) -> Option<Divisor> {
        if divisor == 0 {
            return None;
        }
        let twos = divisor.trailing_zeros();
        let odd = divisor >> twos;
        // The low 64 bits' inverse, then one Newton step to 128.
        let low = i128::from(integer::inv_mod_2_64(odd as u64));
        let inverse = low.wrapping_mul(2_i128.wrapping_sub(odd.wrapping_mul(low)));
        Some(Divisor {
            twos,
            inverse,
            odd_length: Cells::length(odd.unsigned_abs()),
        })
    }

    // numerator / divisor for a magnitude below 2^126, none where it is not exact. The candidate
    // times the odd part is the numerator modulo 2^128, so it is the quotient where that product
    // cannot reach 2^127; an exact quotient's lengths add to one more than the numerator's at
    // most, so none is turned away.
    #[inline]
    fn exact(self, numerator: i128) -> Option<i128> {
        let odd_part = numerator >> self.twos;
        let quotient = odd_part.wrapping_mul(self.inverse);
        let whole = odd_part << self.twos == numerator;
        let reached = Cells::length(quotient.unsigned_abs()) + self.odd_length;
        (whole && reached < i128::BITS).then_some(quotient)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    #[test]
    fn a_divisor_divides_at_the_ends_of_its_range() {
        let top = i128::MAX >> 1;
        for (numerator, divisor) in [
            (0, 7),
            (top, top),
            (-top, top),
            (top, -1),
            (-top, 1),
            (-(1 << 125), 1 << 125),
            (1 << 125, -(1 << 62)),
            (((1 << 62) - 1) * ((1 << 63) + 1), (1 << 63) + 1),
        ] {
            let exact = super::Divisor::new(divisor).unwrap().exact(numerator);
            assert_eq!(exact, Some(numerator / divisor), "{numerator} / {divisor}");
        }
        assert!(super::Divisor::new(0).is_none());
        assert_eq!(super::Divisor::new(6).unwrap().exact(9), None);
        assert_eq!(super::Divisor::new(6).unwrap().exact(8), None);
    }

    proptest! {
        #[test]
        fn a_divisor_gives_the_quotient_where_it_is_exact_and_nothing_elsewhere(
            quotient in any::<i128>(),
            divisor in any::<i128>(),
            narrow in 3_u32..127,
            remainder in prop_oneof![Just(0_i128), -5_i128..=5, any::<i128>().prop_map(|r| r >> 2)],
        ) {
            // Lengths adding to 125 at most, and a remainder below 2^125.
            let quotient = quotient >> narrow;
            let divisor = match divisor >> (129 - narrow) {
                0 => 1,
                divisor => divisor,
            };
            let numerator = quotient * divisor + remainder;
            let expected = (numerator % divisor == 0).then(|| numerator / divisor);
            prop_assert_eq!(super::Divisor::new(divisor).unwrap().exact(numerator), expected);
        }
    }
}
