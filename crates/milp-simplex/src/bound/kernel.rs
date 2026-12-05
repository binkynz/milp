//! Fraction-free Gaussian elimination with Sylvester back-substitution and Hadamard's determinant bound, beside our own prime-modulus contradiction screen.
//!
//! In checked integers (384 bits, then 3,584 for the correction's wide pass), the right-hand sides over their common denominator, the smallest nonzero entry as pivot, eliminating only rows below the pivot and recovering unknowns by exact integer back-substitution; a dependent row with a nonzero right-hand side, an overflow or a system past 2^23 entry updates gives no solution. Hadamard's bound and the prime-residue rank screen (`kernel/screen.rs`) refuse infeasible wide-pass kernels before elimination.
//!
//! # References
//!
//! - Erwin H. Bareiss (1968). Sylvester's identity and multistep integer-preserving Gaussian elimination. Mathematics of Computation 22(103):565-578.
//! - Jacques Hadamard (1893). Résolution d'une question relative aux déterminants. Bulletin des Sciences Mathématiques 17:240-246.

mod screen {
    //! Hadamard determinant bound and prime-modulus contradiction screening for exact kernels.
    //!
    //! # References
    //!
    //! - Jacques Hadamard (1893). Résolution d'une question relative aux déterminants. Bulletin des Sciences Mathématiques 17:240-246.

    use crate::bound::effort;
    use crate::exact::integer;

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

        // Whether every entry the fraction-free elimination of the integer matrix `[A | b]` forms
        // stays inside the type: each is a minor, of magnitude at most 2^H with H the smaller of the
        // rows' and the columns' norm products in bits, so a step's products and their difference
        // stay below 2^(2H+1), and with the sign 2H + 2 bits, kept below the width with one to
        // spare. A norm of zero adds nothing; a side whose squares leave the type admits nothing.
        #[cfg(test)]
        pub(super) fn admits<I: integer::Integer>(matrix: &[I], width: usize) -> bool {
            let Some((row_count, words, nz_bits)) = nz_bitmap(matrix, width) else {
                return false;
            };
            Hadamard::admits_indexed(matrix, &nz_bits, (row_count, width, words))
        }

        pub(super) fn admits_indexed<I: integer::Integer>(
            matrix: &[I],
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
                        let Some(entry) = line.get(col) else {
                            return false;
                        };
                        let Some(sq) = entry.checked_mul(entry) else {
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

        #[cfg(test)]
        pub(super) fn square<'a, I: integer::Integer + 'a>(
            entries: impl Iterator<Item = &'a I>,
        ) -> Option<Hadamard> {
            let mut sum = I::ZERO;
            for entry in entries {
                sum = sum.checked_add(&entry.checked_mul(entry)?)?;
            }
            Hadamard::from_sum(&sum)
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

        // Whether `[A | b]`, rows of `width` entries with b last, has rank `width` modulo the prime:
        // then it has rank `width` over the rationals too, more than A's `width − 1` columns can
        // have, so A δ = b has no solution. False says nothing. `effort` gains each residue taken as
        // an integer operation and each entry an elimination step updated as a scanned one.
        #[cfg(test)]
        pub(super) fn contradicts<I: integer::Integer>(
            matrix: &[I],
            width: usize,
            effort: &mut effort::Effort,
        ) -> bool {
            let Some((row_count, words, nz_bits)) = nz_bitmap(matrix, width) else {
                return false;
            };
            Residue::contradicts_indexed(matrix, &nz_bits, (row_count, width, words), effort)
        }

        pub(super) fn contradicts_indexed<I: integer::Integer>(
            matrix: &[I],
            nz_bits: &[u64],
            (row_count, width, words): (usize, usize, usize),
            effort: &mut effort::Effort,
        ) -> bool {
            if width == 0 || row_count < width {
                return false;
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
                        if let (Some(entry), Some(slot)) = (line.get(col), out.get_mut(col)) {
                            *slot = entry.residue(Residue::PRIME);
                        }
                    }
                }
            }

            let mut rank = 0;
            let mut lead_nz: Vec<(usize, u64)> = Vec::with_capacity(width);
            for column in 0..width {
                let Some(found) = (rank..rows.len()).find(|&row| {
                    rows.get(row)
                        .and_then(|line| line.get(column))
                        .is_some_and(|&entry| entry != 0)
                }) else {
                    return false;
                };
                rows.swap(rank, found);
                lead_nz.clear();
                let Some(lead) = rows.get(rank) else {
                    return false;
                };
                let piv_val = lead.get(column).copied().unwrap_or(0);
                for (col, &val) in lead.iter().enumerate().skip(column) {
                    if val != 0 {
                        lead_nz.push((col, val));
                    }
                }
                let inverse = Residue::power(piv_val, Residue::PRIME - 2);
                for line in rows.iter_mut().skip(rank + 1) {
                    let factor = Residue::product(line.get(column).copied().unwrap_or(0), inverse);
                    if factor == 0 {
                        continue;
                    }
                    effort.scanned(effort::Effort::count(width));
                    for &(col, above) in &lead_nz {
                        if let Some(entry) = line.get_mut(col) {
                            let less = Residue::product(factor, above);
                            *entry = Residue::sub_mod(*entry, less);
                        }
                    }
                }
                rank += 1;
            }
            true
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
}

use crate::bound::effort;
use crate::exact::integer;

// The dense part of the correction's system that no singleton peels off, solved exactly. The
// right-hand sides are brought to integers over their common denominator, and every entry after
// a step is a minor of that integer matrix, so each division by the last pivot is exact.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Kernel;

impl Kernel {
    // rows² × width beyond this is refused: the elimination is dense, and a kernel this large
    // has minors far past what either width holds anyway.
    pub(crate) const LARGEST: u64 = 1 << 23;

    // δ with Σ_c a_rc δ_c = rhs_r for every row, zero off the pivot columns; none where a row
    // contradicts the others, an entry leaves the integer's range, or the system is too large.
    // `allowance` is the entry updates the caller still lets its kernels spend: a system past it
    // is refused too, and one that is eliminated takes its rows² × width from it, solved or not.
    // On the correction-only type a system whose entries Hadamard's bound does not keep inside
    // the range is refused before the elimination, its rows² × width taken all the same.
    // `effort` gains what the kernel did as it goes, so every exit keeps it: each right-hand side
    // brought to the common denominator and each solved value as a fraction operation, each entry
    // of the matrix built, read by the checks or copied with its pivot row as an integer
    // operation, the residues' steps as scanned entries, and each entry an elimination step
    // updated as the kernel's own.
    pub(crate) fn solve<I: integer::Integer>(
        rows: &[(Vec<(u32, i64)>, integer::Fraction<I>)],
        columns: u32,
        (allowance, effort): (&mut u64, &mut effort::Effort),
    ) -> Option<Vec<integer::Fraction<I>>> {
        let columns = usize::try_from(columns).ok()?;
        let width = columns.checked_add(1)?;
        let count = u64::try_from(rows.len()).ok()?;
        let work = count
            .checked_mul(count)?
            .checked_mul(u64::try_from(width).ok()?)?;
        if work > Kernel::LARGEST {
            effort.refuse(effort::Refusal::Size);
            return None;
        }
        if work > *allowance {
            effort.refuse(effort::Refusal::Allowance);
            return None;
        }
        *allowance -= work;

        // The right-hand sides over their least common denominator, so only that column grows
        // with it and the coefficients' minors stay those of the system.
        let mut common = I::ONE;
        for (_, rhs) in rows {
            effort.fraction::<I>(1);
            let shared = common.gcd(&rhs.denominator())?;
            common = common.checked_mul(&integer::Division::exact(&rhs.denominator(), &shared)?)?;
        }
        let words = width.div_ceil(64);
        let mut matrix = vec![I::ZERO; rows.len().checked_mul(width)?];
        let mut nz_bits = vec![0_u64; rows.len().checked_mul(words)?];
        let entries = effort::Effort::count(matrix.len());
        effort.integer::<I>(entries);
        for ((terms, rhs), (line, bits)) in rows
            .iter()
            .zip(matrix.chunks_mut(width).zip(nz_bits.chunks_mut(words)))
        {
            for &(column, value) in terms {
                if value == 0 {
                    continue;
                }
                let col = usize::try_from(column).ok()?;
                *line.get_mut(col)? = I::from_i128(i128::from(value));
                *bits.get_mut(col / 64)? |= 1_u64 << (col % 64);
            }
            let rhs_val = rhs
                .numerator()
                .checked_mul(&integer::Division::exact(&common, &rhs.denominator())?)?;
            *line.last_mut()? = rhs_val;
            if rhs_val != I::ZERO {
                *bits.get_mut(columns / 64)? |= 1_u64 << (columns % 64);
            }
        }
        if I::CORRECTION_ONLY {
            // Hadamard's bound squares every entry, by row and by column.
            effort.integer::<I>(entries.saturating_mul(2));
            if !screen::Hadamard::admits_indexed(&matrix, &nz_bits, (rows.len(), width, words)) {
                effort.refuse(effort::Refusal::Hadamard);
                return None;
            }
            if screen::Residue::contradicts_indexed(
                &matrix,
                &nz_bits,
                (rows.len(), width, words),
                effort,
            ) {
                effort.refuse(effort::Refusal::Contradiction);
                return None;
            }
        }

        let mut previous = I::ONE;
        let mut pivots = Vec::new();
        let mut used = vec![false; columns];
        let mut dead = vec![false; rows.len()];
        let mut pivot_row = vec![I::ZERO; width];
        let mut piv_bits = vec![0_u64; words];
        for step in 0..rows.len() {
            // The pivot row's copy and the search for its pivot.
            effort.integer::<I>(effort::Effort::count(width));
            let step_bits = nz_bits.chunks(words).nth(step)?;
            piv_bits.copy_from_slice(step_bits);
            let step_line = matrix.chunks(width).nth(step)?;
            let mut chosen: Option<usize> = None;
            for (word_idx, &word) in piv_bits.iter().enumerate() {
                let mut mask = word;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let col = word_idx * 64 + bit;
                    let val = *step_line.get(col)?;
                    *pivot_row.get_mut(col)? = val;
                    if col < columns
                        && !*used.get(col)?
                        && val != I::ZERO
                        && chosen.is_none_or(|best| {
                            let best_val = pivot_row.get(best).copied().unwrap_or(I::ZERO);
                            val.cmp_magnitude(&best_val) == std::cmp::Ordering::Less
                        })
                    {
                        chosen = Some(col);
                    }
                }
            }
            let Some(column) = chosen else {
                // The row is a combination of the rows before it: consistent only with nothing left.
                if *step_line.last()? != I::ZERO {
                    effort.refuse(effort::Refusal::Contradiction);
                    return None;
                }
                *dead.get_mut(step)? = true;
                continue;
            };

            let pivot = *pivot_row.get(column)?;
            let skip_prev = previous == I::ONE;
            let skip_same = (I::CORRECTION_ONLY || pivot == I::ONE) && pivot == previous;
            let divisor = integer::Divisor::new(&previous)?;
            let col_word = column / 64;
            let col_mask = 1_u64 << (column % 64);
            for ((line, line_bits), &gone) in matrix
                .chunks_mut(width)
                .zip(nz_bits.chunks_mut(words))
                .zip(dead.iter())
                .skip(step + 1)
            {
                if gone {
                    continue;
                }
                let has_factor = (*line_bits.get(col_word)? & col_mask) != 0;
                let factor = if has_factor {
                    *line.get(column)?
                } else {
                    I::ZERO
                };
                if factor == I::ZERO && pivot == previous {
                    continue;
                }
                effort.kernel::<I>(effort::Effort::count(width));
                if factor == I::ZERO {
                    for (word_idx, word) in line_bits.iter_mut().enumerate() {
                        let mut mask = *word;
                        if mask == 0 {
                            continue;
                        }
                        let mut updated_word = mask;
                        while mask != 0 {
                            let bit = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            let col = word_idx * 64 + bit;
                            let entry = line.get_mut(col)?;
                            if *entry == I::ZERO {
                                updated_word &= !(1_u64 << bit);
                                continue;
                            }
                            if I::CORRECTION_ONLY && *entry == previous {
                                *entry = pivot;
                                continue;
                            }
                            let product = pivot.checked_mul(entry)?;
                            let next = if skip_prev {
                                product
                            } else {
                                divisor.exact_bareiss(&product)?
                            };
                            *entry = next;
                            if next == I::ZERO {
                                updated_word &= !(1_u64 << bit);
                            }
                        }
                        *word = updated_word;
                    }
                    continue;
                }
                for (word_idx, (word, &p_word)) in line_bits.iter_mut().zip(&piv_bits).enumerate() {
                    let mut mask = if skip_same { p_word } else { *word | p_word };
                    if mask == 0 {
                        continue;
                    }
                    let mut updated_word = *word;
                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let bit_flag = 1_u64 << bit;
                        let col = word_idx * 64 + bit;
                        let entry = line.get_mut(col)?;
                        let has_above = (p_word & bit_flag) != 0;
                        if !has_above {
                            if *entry == I::ZERO {
                                updated_word &= !bit_flag;
                                continue;
                            }
                            if I::CORRECTION_ONLY && *entry == previous {
                                *entry = pivot;
                                continue;
                            }
                            let product = pivot.checked_mul(entry)?;
                            let next = if skip_prev {
                                product
                            } else {
                                divisor.exact_bareiss(&product)?
                            };
                            *entry = next;
                            if next == I::ZERO {
                                updated_word &= !bit_flag;
                            }
                            continue;
                        }
                        let above = pivot_row.get(col)?;
                        let product = if *entry == I::ZERO {
                            factor.checked_mul(above)?.checked_neg()?
                        } else {
                            pivot
                                .checked_mul(entry)?
                                .checked_sub(&factor.checked_mul(above)?)?
                        };
                        let next = if skip_prev {
                            product
                        } else {
                            divisor.exact_bareiss(&product)?
                        };
                        *entry = next;
                        if next == I::ZERO {
                            updated_word &= !bit_flag;
                        } else {
                            updated_word |= bit_flag;
                        }
                    }
                    *word = updated_word;
                }
            }
            for (word_idx, &word) in piv_bits.iter().enumerate() {
                let mut mask = word;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let col = word_idx * 64 + bit;
                    *pivot_row.get_mut(col)? = I::ZERO;
                }
            }
            previous = pivot;
            *used.get_mut(column)? = true;
            pivots.push((step, column, pivot));
        }

        // Forward Bareiss leaves an upper-triangular system on the pivot columns with final
        // determinant `previous`; back-substitution recovers `x_i = previous · common · δ_{col_i}`
        // exactly by Sylvester's identity without updating already-pivoted rows across non-pivot
        // columns.
        let denominator = previous.checked_mul(&common)?;
        let mut scaled_x = vec![I::ZERO; pivots.len()];
        for idx in (0..pivots.len()).rev() {
            let &(step, _, piv) = pivots.get(idx)?;
            let line = matrix.chunks(width).nth(step)?;
            let rhs = *line.last()?;
            let x_val = if idx + 1 == pivots.len() {
                rhs
            } else {
                let mut acc = previous.checked_mul(&rhs)?;
                for (&(_, col_j, _), &x_j) in
                    pivots.get(idx + 1..)?.iter().zip(scaled_x.get(idx + 1..)?)
                {
                    if x_j == I::ZERO {
                        continue;
                    }
                    let coeff = *line.get(col_j)?;
                    if coeff == I::ZERO {
                        continue;
                    }
                    acc = acc.checked_sub(&coeff.checked_mul(&x_j)?)?;
                }
                integer::Division::exact(&acc, &piv)?
            };
            *scaled_x.get_mut(idx)? = x_val;
        }
        let mut solution = vec![integer::Fraction::ZERO; columns];
        for (&(_, column, _), x_val) in pivots.iter().zip(scaled_x) {
            effort.fraction::<I>(1);
            *solution.get_mut(column)? = integer::Fraction::new(x_val, denominator)?;
        }
        Some(solution)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_exact::integer::Integer as _;
    use milp_exact::{integer, vast, wide};

    use super::screen;
    use crate::bound::{effort, kernel};
    use crate::counter;

    type Fraction = integer::Fraction<wide::Wide>;
    type VastFraction = integer::Fraction<vast::Vast>;

    type System = Vec<(Vec<(u32, i64)>, Fraction)>;

    fn widen_fraction<I: integer::Integer>(value: integer::Fraction<I>) -> VastFraction {
        let num = value.numerator().narrow().map_or_else(
            || vast::Vast::from_i128(value.numerator().to_i128().unwrap()),
            vast::Vast::from_wide,
        );
        let den = value.denominator().narrow().map_or_else(
            || vast::Vast::from_i128(value.denominator().to_i128().unwrap()),
            vast::Vast::from_wide,
        );
        VastFraction::new(num, den).unwrap()
    }

    fn vast_fraction(value: VastFraction) -> VastFraction {
        value
    }

    fn mul_vast(a: VastFraction, b: VastFraction) -> VastFraction {
        VastFraction::new(
            a.numerator().checked_mul(&b.numerator()).unwrap(),
            a.denominator().checked_mul(&b.denominator()).unwrap(),
        )
        .unwrap()
    }

    fn div_vast(a: VastFraction, b: VastFraction) -> VastFraction {
        VastFraction::new(
            a.numerator().checked_mul(&b.denominator()).unwrap(),
            a.denominator().checked_mul(&b.numerator()).unwrap(),
        )
        .unwrap()
    }

    // The rank of the rows, in exact fractions.
    fn rank(mut rows: Vec<Vec<VastFraction>>) -> usize {
        let width = rows.first().map_or(0, Vec::len);
        let mut rank = 0;
        for column in 0..width {
            let entry = |rows: &[Vec<VastFraction>], row: usize| -> VastFraction {
                *rows.get(row).unwrap().get(column).unwrap()
            };
            let Some(pivot) = (rank..rows.len()).find(|&row| !entry(&rows, row).is_zero()) else {
                continue;
            };
            rows.swap(rank, pivot);
            let lead = rows.get(rank).unwrap().clone();
            let head = *lead.get(column).unwrap();
            for row in rows.iter_mut().skip(rank + 1) {
                let factor = div_vast(*row.get(column).unwrap(), head);
                for (entry, &above) in row.iter_mut().zip(&lead) {
                    *entry = entry.checked_sub(mul_vast(factor, above)).unwrap();
                }
            }
            rank += 1;
        }
        rank
    }

    fn system(columns: u32) -> impl Strategy<Value = System> {
        let row = (
            prop::collection::vec(-4_i64..=4, columns as usize),
            -20_i64..=20,
            1_i64..=6,
        )
            .prop_map(|(values, numerator, denominator)| {
                let terms = (0_u32..)
                    .zip(values)
                    .filter(|&(_, value)| value != 0)
                    .collect();
                let rhs = Fraction::new(
                    wide::Wide::from_i128(i128::from(numerator)),
                    wide::Wide::from_i128(i128::from(denominator)),
                )
                .unwrap();
                (terms, rhs)
            });
        prop::collection::vec(row, 1..6)
    }

    // A dense n × n system of coefficients of 34 to 35 bits, from a fixed sequence, and
    // right-hand sides 1..=n: no singleton peels off it, and its minors grow about 35 bits a row.
    fn dense<I: integer::Integer>(size: u32) -> Vec<(Vec<(u32, i64)>, integer::Fraction<I>)> {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        (0..size)
            .map(|row| {
                let terms = (0..size)
                    .map(|column| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        let magnitude = (1_i64 << 34) + i64::try_from(state >> 30).unwrap();
                        (
                            column,
                            if state & 1 == 0 {
                                magnitude
                            } else {
                                -magnitude
                            },
                        )
                    })
                    .collect();
                (
                    terms,
                    integer::Fraction::integer(I::from_i128(i128::from(row) + 1)),
                )
            })
            .collect()
    }

    fn power(bits: u32) -> wide::Wide {
        wide::Wide::ONE.checked_shl(bits).unwrap()
    }

    // Arbitrary-width unsigned integer stored as little-endian u64 limbs for Hadamard product bounds.
    struct BigLimbs(Vec<u64>);

    impl BigLimbs {
        fn one() -> BigLimbs {
            BigLimbs(vec![1])
        }

        fn mul_u64_limbs(&mut self, rhs: &[u64]) {
            let mut out = vec![0_u64; self.0.len() + rhs.len()];
            for (i, &a) in self.0.iter().enumerate() {
                let mut carry = 0_u128;
                for (j, &b) in rhs.iter().enumerate() {
                    let slot = out.get_mut(i + j).unwrap();
                    let prod = u128::from(a) * u128::from(b) + u128::from(*slot) + carry;
                    *slot = prod as u64;
                    carry = prod >> 64;
                }
                if carry != 0 {
                    let tail = out.get_mut(i + rhs.len()).unwrap();
                    *tail = tail.wrapping_add(carry as u64);
                }
            }
            while out.last() == Some(&0) {
                out.pop();
            }
            self.0 = out;
        }

        // The least k with value <= 2^k.
        fn ceiling_log(&self) -> u64 {
            if self.0.is_empty() || self.0 == [1] {
                return 0;
            }
            let mut sub = self.0.clone();
            for limb in &mut sub {
                if *limb > 0 {
                    *limb -= 1;
                    break;
                }
                *limb = u64::MAX;
            }
            while sub.last() == Some(&0) {
                sub.pop();
            }
            if let Some(&top) = sub.last() {
                u64::try_from(sub.len() - 1).unwrap() * 64 + u64::from(64 - top.leading_zeros())
            } else {
                0
            }
        }
    }

    fn row_square_limbs(values: &[i64]) -> Vec<u64> {
        let mut s0 = 0_u64;
        let mut s1 = 0_u64;
        let mut s2 = 0_u64;
        for &entry in values {
            let mag = u128::from(entry.unsigned_abs());
            let sq = mag * mag;
            let lo = sq as u64;
            let hi = (sq >> 64) as u64;
            let (next0, c0) = s0.overflowing_add(lo);
            s0 = next0;
            let (next1, c1) = s1.overflowing_add(hi);
            let (next1, c2) = next1.overflowing_add(u64::from(c0));
            s1 = next1;
            s2 = s2.saturating_add(u64::from(c1 || c2));
        }
        let sum = [s0, s1, s2];
        let mut len = 3;
        while len > 0 && sum.get(len - 1) == Some(&0) {
            len -= 1;
        }
        sum.get(..len).unwrap().to_vec()
    }

    fn matrix(rows: &[&[i128]]) -> Vec<wide::Wide> {
        rows.iter()
            .flat_map(|row| row.iter().map(|&value| wide::Wide::from_i128(value)))
            .collect()
    }

    #[test]
    fn a_square_system_is_solved_and_a_contradiction_refused() {
        let one = |value: i128| Fraction::integer(wide::Wide::from_i128(value));
        let solved = kernel::Kernel::solve(
            &[
                (vec![(0, 2), (1, 1)], one(3)),
                (vec![(0, 1), (1, 3)], one(4)),
            ],
            2,
            (
                &mut { kernel::Kernel::LARGEST },
                &mut effort::Effort::default(),
            ),
        )
        .unwrap();
        assert_eq!(solved, vec![one(1), one(1)]);

        let contradiction = [
            (vec![(0, 1), (1, 1)], one(1)),
            (vec![(0, 2), (1, 2)], one(3)),
        ];
        assert_eq!(
            kernel::Kernel::solve(
                &contradiction,
                2,
                (
                    &mut { kernel::Kernel::LARGEST },
                    &mut effort::Effort::default()
                )
            ),
            None
        );
    }

    // A kernel's work is counted on every exit: a contradiction found after its steps keeps them,
    // and a system past the allowance, refused before anything is read, counts nothing. Each exit
    // names its cause.
    #[test]
    fn a_refused_kernel_keeps_the_work_it_did() {
        let one = |value: i128| Fraction::integer(wide::Wide::from_i128(value));
        let contradiction = [
            (vec![(0, 1), (1, 1)], one(1)),
            (vec![(0, 2), (1, 2)], one(3)),
        ];
        let mut eff = effort::Effort::default();
        assert_eq!(
            kernel::Kernel::solve(
                &contradiction,
                2,
                (&mut { kernel::Kernel::LARGEST }, &mut eff)
            ),
            None
        );
        // Two right-hand sides to the common denominator; six entries built and two pivot rows
        // copied of three; one row eliminated over three entries.
        assert_eq!(eff.narrow(), (3, 2, 12));
        assert_eq!(eff.wide(), (0, 0, 0));
        assert_eq!(eff.refusal(), Some(effort::Refusal::Contradiction));

        let mut untouched = effort::Effort::default();
        assert_eq!(
            kernel::Kernel::solve(&contradiction, 2, (&mut 11, &mut untouched)),
            None
        );
        assert_eq!(untouched.operations(), 0);
        assert_eq!(
            (untouched.pass(), untouched.scan()),
            (counter::Pass::NONE, counter::Pass::NONE)
        );
        assert_eq!(untouched.refusal(), Some(effort::Refusal::Allowance));
    }

    #[test]
    fn a_system_past_the_allowance_is_refused_and_one_within_it_is_charged() {
        let one = |value: i128| Fraction::integer(wide::Wide::from_i128(value));
        let system = [
            (vec![(0, 2), (1, 1)], one(3)),
            (vec![(0, 1), (1, 3)], one(4)),
        ];
        // Two rows over two columns and the right-hand side: 2 × 2 × 3 entry updates.
        let mut allowance = 11;
        assert_eq!(
            kernel::Kernel::solve(&system, 2, (&mut allowance, &mut effort::Effort::default())),
            None
        );
        assert_eq!(allowance, 11);

        let mut allowance = 20;
        assert_eq!(
            kernel::Kernel::solve(&system, 2, (&mut allowance, &mut effort::Effort::default())),
            Some(vec![one(1), one(1)])
        );
        assert_eq!(allowance, 8);
    }

    #[test]
    fn a_dense_kernel_past_384_bits_is_solved_only_by_the_correction_only_type() {
        let narrow = kernel::Kernel::solve(
            &dense::<wide::Wide>(10),
            10,
            (
                &mut { kernel::Kernel::LARGEST },
                &mut effort::Effort::default(),
            ),
        );
        assert_eq!(narrow, None);

        let system = dense::<vast::Vast>(10);
        let solution = kernel::Kernel::solve(
            &system,
            10,
            (
                &mut { kernel::Kernel::LARGEST },
                &mut effort::Effort::default(),
            ),
        )
        .unwrap();
        for (terms, rhs) in &system {
            let mut value = VastFraction::ZERO;
            for &(column, a) in terms {
                let x = vast_fraction(*solution.get(column as usize).unwrap());
                value = value.checked_add(x.scaled(a).unwrap()).unwrap();
            }
            assert_eq!(value, vast_fraction(*rhs));
        }
        // The solution's denominator, a 10 × 10 determinant, is past 384 bits' reach for a product.
        let largest = solution
            .iter()
            .map(|x| x.denominator().bit_length())
            .max()
            .unwrap();
        assert!(largest > 192, "{largest}");
    }

    #[test]
    fn a_kernel_hadamard_puts_past_3584_bits_is_refused_before_its_work_but_charged() {
        let system = dense::<vast::Vast>(56);
        let mut allowance = kernel::Kernel::LARGEST;
        let mut eff = effort::Effort::default();
        assert_eq!(
            kernel::Kernel::solve(&system, 56, (&mut allowance, &mut eff)),
            None
        );
        assert_eq!(allowance, kernel::Kernel::LARGEST - 56 * 56 * 57);
        assert_eq!(eff.refusal(), Some(effort::Refusal::Hadamard));
    }

    // 205 rows over 205 columns and the right-hand side are past the size cap, whatever the
    // allowance left: refused before anything is read, for its size.
    #[test]
    fn a_kernel_past_the_size_cap_is_refused_for_its_size() {
        let system = dense::<wide::Wide>(205);
        let mut eff = effort::Effort::default();
        assert_eq!(
            kernel::Kernel::solve(&system, 205, (&mut { u64::MAX }, &mut eff)),
            None
        );
        assert_eq!(eff.operations(), 0);
        assert_eq!(eff.refusal(), Some(effort::Refusal::Size));
    }

    #[test]
    fn the_bound_admits_up_to_the_width_less_three_bits() {
        // Rows of squared norm 2^381 and 2^380 + 2^191 + 1 both fit 2H + 3 ≤ 384.
        let exact = [power(190), power(190)];
        assert!(screen::Hadamard::admits(&exact, 2));
        let odd = [power(190).checked_add(wide::Wide::ONE).unwrap()];
        assert!(screen::Hadamard::admits(&odd, 1));

        // One more in the second entry puts the row past 2^381, and the columns are further still.
        let over = [power(190), power(190).checked_add(wide::Wide::ONE).unwrap()];
        assert!(!screen::Hadamard::admits(&over, 2));
    }

    #[test]
    fn the_smaller_side_decides_and_zero_lines_add_nothing() {
        // Two rows of norm² 2^200 each give 2^400 on the rows; the one nonzero column gives 2^201.
        let tall = [power(100), wide::Wide::ZERO, power(100), wide::Wide::ZERO];
        assert!(screen::Hadamard::admits(&tall, 2));
        // A square past the type refuses its side only.
        assert!(!screen::Hadamard::admits(&[power(200)], 1));
        assert!(!screen::Hadamard::admits(&[wide::Wide::ONE], 0));
    }

    #[test]
    fn the_correction_only_type_admits_kernels_no_narrow_one_could() {
        let wide = vast::Vast::from_wide(power(300));
        assert!(screen::Hadamard::admits(&[wide; 4], 2));
        assert!(!screen::Hadamard::admits(&[power(300); 4], 2));
    }

    #[test]
    fn an_overdetermined_inconsistent_system_contradicts() {
        // x = 1, y = 2, x + y = 4: [A | b] has rank 3.
        let system = matrix(&[&[1, 0, 1], &[0, 1, 2], &[1, 1, 4]]);
        assert!(screen::Residue::contradicts(
            &system,
            3,
            &mut effort::Effort::default()
        ));
    }

    #[test]
    fn a_consistent_or_dependent_system_says_nothing() {
        // x + y = 3 twice over: rank 2 < 3.
        let consistent = matrix(&[&[1, 1, 3], &[2, 2, 6], &[1, 0, 1]]);
        assert!(!screen::Residue::contradicts(
            &consistent,
            3,
            &mut effort::Effort::default()
        ));
        // Fewer rows than the width can never have full column rank.
        assert!(!screen::Residue::contradicts(
            &matrix(&[&[1, 0, 5]]),
            3,
            &mut effort::Effort::default()
        ));
        // x + y = 1 and 2x + 2y = 3 contradict, but A's rank is 1, so the augmented rank is 2 < 3.
        let dependent = matrix(&[&[1, 1, 1], &[2, 2, 3]]);
        assert!(!screen::Residue::contradicts(
            &dependent,
            3,
            &mut effort::Effort::default()
        ));
    }

    #[test]
    fn residues_of_wide_values_reduce_their_whole_value() {
        let large = vast::Vast::from_i128(1 << 100)
            .checked_mul_i128(1 << 100)
            .unwrap();
        // 2^200 modulo 2^61 − 1 is 2^(200 mod 61) = 2^17.
        assert_eq!(large.residue((1 << 61) - 1), 1 << 17);
        assert_eq!(
            large.checked_neg().unwrap().residue((1 << 61) - 1),
            (1 << 61) - 1 - (1 << 17)
        );
        assert_eq!(wide::Wide::from_i128(-5).residue(7), 2);
    }

    proptest! {
        #[test]
        fn a_solution_satisfies_every_row_and_none_comes_only_from_a_contradiction(
            system in (1_u32..6).prop_flat_map(system),
            columns in Just(6_u32),
        ) {
            let width = columns as usize;
            let dense: Vec<Vec<VastFraction>> = system
                .iter()
                .map(|(terms, _)| {
                    let mut row = vec![VastFraction::ZERO; width];
                    for &(column, value) in terms {
                        *row.get_mut(column as usize).unwrap() =
                            VastFraction::integer(vast::Vast::from_i128(i128::from(value)));
                    }
                    row
                })
                .collect();
            let augmented: Vec<Vec<VastFraction>> = dense
                .iter()
                .zip(&system)
                .map(|(row, (_, rhs))| {
                    let mut row = row.clone();
                    row.push(widen_fraction(*rhs));
                    row
                })
                .collect();

            match kernel::Kernel::solve(&system, columns, (&mut { kernel::Kernel::LARGEST }, &mut effort::Effort::default())) {
                Some(solution) => {
                    prop_assert_eq!(solution.len(), width);
                    for (row, (_, rhs)) in dense.iter().zip(&system) {
                        let mut value = VastFraction::ZERO;
                        for (&a, &x) in row.iter().zip(&solution) {
                            value = value
                                .checked_add(mul_vast(a, widen_fraction(x)))
                                .unwrap();
                        }
                        prop_assert_eq!(value, widen_fraction(*rhs));
                    }
                }
                None => prop_assert!(rank(augmented) > rank(dense)),
            }
        }

        #[test]
        fn the_rounded_product_bounds_the_exact_one_closely(
            entries in prop::collection::vec(any::<i64>(), 1..40),
            width in 1_usize..6,
        ) {
            let matrix: Vec<vast::Vast> = entries.iter().map(|&entry| vast::Vast::from_i128(i128::from(entry))).collect();
            let mut exact = BigLimbs::one();
            let mut bound = screen::Hadamard::ONE;
            for (line, values) in matrix.chunks(width).zip(entries.chunks(width)) {
                let square = row_square_limbs(values);
                if !square.is_empty() {
                    exact.mul_u64_limbs(&square);
                }
                bound = bound.times(screen::Hadamard::square(line.iter()).unwrap()).unwrap();
            }
            let floor = exact.ceiling_log();
            let rows = u64::try_from(matrix.len().div_ceil(width)).unwrap();
            prop_assert!(u64::from(bound.bits()) >= floor);
            prop_assert!(u64::from(bound.bits()) <= floor + rows);
        }

        // A system built with a known solution never contradicts.
        #[test]
        fn a_system_with_a_solution_never_contradicts(
            coefficients in prop::collection::vec(-50_i128..50, 12),
            solution in prop::collection::vec(-9_i128..9, 3),
        ) {
            let rows: Vec<Vec<i128>> = coefficients
                .chunks(3)
                .map(|row| {
                    let rhs = row.iter().zip(&solution).map(|(a, x)| a * x).sum();
                    let mut line = row.to_vec();
                    line.push(rhs);
                    line
                })
                .collect();
            let lines: Vec<&[i128]> = rows.iter().map(Vec::as_slice).collect();
            prop_assert!(!screen::Residue::contradicts(&matrix(&lines), 4, &mut effort::Effort::default()));
        }
    }

    #[test]
    fn forward_bareiss_back_substitution_handles_wide_underdetermined_and_rank_deficient_systems() {
        // 4 equations in 10 unknowns with negative pivots and a dependent row (row 3 = row 0 - 2*row 1).
        let frac = |n: i128, d: i128| {
            Fraction::new(wide::Wide::from_i128(n), wide::Wide::from_i128(d)).unwrap()
        };
        let system: System = vec![
            (vec![(0, -3), (2, 5), (5, 7), (9, -2)], frac(11, 6)),
            (vec![(0, 6), (2, -4), (4, 3), (7, 1)], frac(-5, 4)),
            (vec![(2, 2), (4, -5), (6, 9), (8, -4)], frac(7, 3)),
            (
                vec![(0, -15), (2, 13), (4, -6), (5, 7), (7, -2), (9, -2)],
                frac(13, 3),
            ),
        ];

        let sol = kernel::Kernel::solve(
            &system,
            10,
            (
                &mut { kernel::Kernel::LARGEST },
                &mut effort::Effort::default(),
            ),
        )
        .expect("consistent wide rank-deficient system must solve");
        assert_eq!(sol.len(), 10);
        for (terms, rhs) in &system {
            let mut lhs = VastFraction::ZERO;
            for &(col, coeff) in terms {
                let x = widen_fraction(*sol.get(col as usize).unwrap());
                lhs = lhs.checked_add(x.scaled(coeff).unwrap()).unwrap();
            }
            assert_eq!(lhs, widen_fraction(*rhs));
        }

        // Perturbing the dependent row's RHS turns the wide system into a contradiction.
        let mut inconsistent = system;
        inconsistent.get_mut(3).unwrap().1 = frac(14, 3);
        assert!(
            kernel::Kernel::solve(
                &inconsistent,
                10,
                (
                    &mut { kernel::Kernel::LARGEST },
                    &mut effort::Effort::default()
                )
            )
            .is_none()
        );
    }
}
