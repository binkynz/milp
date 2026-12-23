//! Fraction-free Gaussian elimination with Sylvester back-substitution and Hadamard's determinant bound, beside our own prime-modulus contradiction screen.
//!
//! In checked integers (`i128` while every step fits, then 384 bits, or 3,584 for the correction's wide pass), the right-hand sides over their common denominator, the smallest nonzero entry as pivot, eliminating only rows below the pivot and recovering unknowns by exact integer back-substitution; a dependent row with a nonzero right-hand side, an overflow or a system past 2^23 entry updates gives no solution. Hadamard's bound and the prime-residue rank screen (see [`crate::bound::screen`]) refuse infeasible wide-pass kernels before elimination.
//!
//! # References
//!
//! - Erwin H. Bareiss (1968). Sylvester's identity and multistep integer-preserving Gaussian elimination. Mathematics of Computation 22(103):565-578.
//! - Jacques Hadamard (1893). Résolution d'une question relative aux déterminants. Bulletin des Sciences Mathématiques 17:240-246.

mod compact;

use milp_exact::integer;

use crate::bound::{effort, screen};

// The dense part of the correction's system that no singleton peels off, solved exactly. The
// right-hand sides are brought to integers over their common denominator, and every entry after
// a step is a minor of that integer matrix, so each division by the last pivot is exact.
// rows^2 x width beyond this is refused: the elimination is dense, and a kernel this large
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
pub(crate) type Equation<I> = (Vec<(u32, i64)>, integer::Fraction<I>);

pub(crate) fn solve<I: integer::Integer>(
    rows: &[Equation<I>],
    columns: u32,
    spending: (&mut u64, &mut effort::Effort),
) -> Option<Vec<integer::Fraction<I>>> {
    solve_with_budget(rows, columns, spending, None)
}

// `solve`, refused before the elimination step at which `budget`'s stop is reached. Its planned
// part is the caller's to turn into the allowance.
pub(crate) fn solve_with_budget<I: integer::Integer>(
    rows: &[Equation<I>],
    columns: u32,
    (allowance, effort): (&mut u64, &mut effort::Effort),
    budget: Option<effort::Budget>,
) -> Option<Vec<integer::Fraction<I>>> {
    let columns = usize::try_from(columns).ok()?;
    let width = columns.checked_add(1)?;
    let count = u64::try_from(rows.len()).ok()?;
    let work = count
        .checked_mul(count)?
        .checked_mul(u64::try_from(width).ok()?)?;
    if work > LARGEST {
        effort.refuse(effort::Refusal::Size);
        return None;
    }
    if work > *allowance {
        effort.refuse(effort::Refusal::Allowance);
        return None;
    }
    *allowance -= work;

    let mut system = System::assemble(rows, width, effort)?;
    if I::CORRECTION_ONLY {
        system.screen(effort)?;
    }
    system.eliminate(effort, budget)?;
    effort::Budget::halt(budget, effort)?;
    system.substitute(effort)
}

// The extents of a kernel's matrix: its rows, their entries with the right-hand side last, and
// the words of each row's bitmap of nonzeros.
#[derive(Clone, Copy, Debug)]
struct Shape {
    rows: usize,
    width: usize,
    words: usize,
}

// How far an elimination has come, whatever integer it runs in: the next step, the columns
// pivoted on, each pivot's row and column in order, and the matrix's nonzeros, an unset bit
// always a zero.
#[derive(Clone, Debug)]
struct Progress {
    step: usize,
    used: Vec<bool>,
    pivots: Vec<(usize, usize)>,
    nz_bits: Vec<u64>,
}

// The matrix in i128 while every step fits, then in the caller's integer, beside the last pivot.
#[derive(Clone, Debug)]
enum Cells<I> {
    Compact(compact::Cells),
    Full { matrix: Vec<I>, previous: I },
}

// One kernel with its right-hand sides over `common`. The counts and the solution are the same
// whichever integer its steps ran in.
#[derive(Clone, Debug)]
struct System<I> {
    shape: Shape,
    common: I,
    cells: Cells<I>,
    progress: Progress,
}

impl<I: integer::Integer> System<I> {
    fn assemble(
        rows: &[Equation<I>],
        width: usize,
        effort: &mut effort::Effort,
    ) -> Option<System<I>> {
        // The right-hand sides over their least common denominator, so only that column grows
        // with it and the coefficients' minors stay those of the system.
        let mut common = I::ONE;
        for (_, rhs) in rows {
            effort.fraction::<I>(1);
            let shared = common.gcd(&rhs.denominator())?;
            common = common.checked_mul(&integer::Division::exact(&rhs.denominator(), &shared)?)?;
        }
        let shape = Shape {
            rows: rows.len(),
            width,
            words: width.div_ceil(64),
        };
        effort.integer::<I>(effort::Effort::count(shape.rows.checked_mul(width)?));
        let scaled = rows
            .iter()
            .map(|(_, rhs)| {
                rhs.numerator()
                    .checked_mul(&integer::Division::exact(&common, &rhs.denominator())?)
            })
            .collect::<Option<Vec<I>>>()?;

        let narrow: Option<Vec<i128>> = scaled.iter().map(I::to_i128).collect();
        let (cells, nz_bits) = if let Some(narrow) = narrow {
            let (matrix, nz_bits) = System::place(rows, &narrow, shape, (0, i128::from))?;
            (Cells::Compact(compact::Cells::new(matrix, width)), nz_bits)
        } else {
            let lift = |value| I::from_i128(i128::from(value));
            let (matrix, nz_bits) = System::place(rows, &scaled, shape, (I::ZERO, lift))?;
            let previous = I::ONE;
            (Cells::Full { matrix, previous }, nz_bits)
        };
        Some(System {
            shape,
            common,
            cells,
            progress: Progress {
                step: 0,
                used: vec![false; width.checked_sub(1)?],
                pivots: Vec::new(),
                nz_bits,
            },
        })
    }

    // The rows' coefficients and scaled right-hand sides as a dense matrix, with its nonzeros.
    fn place<T: Copy + PartialEq>(
        rows: &[Equation<I>],
        scaled: &[T],
        shape: Shape,
        (zero, lift): (T, impl Fn(i64) -> T),
    ) -> Option<(Vec<T>, Vec<u64>)> {
        let mut matrix = vec![zero; shape.rows.checked_mul(shape.width)?];
        let mut nz_bits = vec![0_u64; shape.rows.checked_mul(shape.words)?];
        let last = shape.width.checked_sub(1)?;
        for (((terms, _), &rhs), (line, bits)) in rows.iter().zip(scaled).zip(
            matrix
                .chunks_mut(shape.width)
                .zip(nz_bits.chunks_mut(shape.words)),
        ) {
            for &(column, value) in terms {
                if value == 0 {
                    continue;
                }
                let col = usize::try_from(column).ok()?;
                *line.get_mut(col)? = lift(value);
                *bits.get_mut(col / 64)? |= 1_u64 << (col % 64);
            }
            *line.get_mut(last)? = rhs;
            if rhs != zero {
                *bits.get_mut(last / 64)? |= 1_u64 << (last % 64);
            }
        }
        Some((matrix, nz_bits))
    }

    // None, with its cause refused, where Hadamard's bound leaves the range or the residues
    // contradict each other.
    fn screen(&self, effort: &mut effort::Effort) -> Option<()> {
        let extents = (self.shape.rows, self.shape.width, self.shape.words);
        let nz_bits = &self.progress.nz_bits;
        // Hadamard's bound squares every entry, by row and by column.
        let entries = effort::Effort::count(self.shape.rows.checked_mul(self.shape.width)?);
        effort.integer::<I>(entries.saturating_mul(2));
        let admitted = match &self.cells {
            Cells::Compact(cells) => {
                screen::Hadamard::admits_lengths::<I>(
                    cells.longest(),
                    self.shape.rows,
                    self.shape.width,
                ) || screen::Hadamard::admits_indexed(
                    (cells.matrix(), |&entry| I::from_i128(entry)),
                    nz_bits,
                    extents,
                )
            }
            Cells::Full { matrix, .. } => {
                screen::Hadamard::admits_indexed((matrix, |&entry: &I| entry), nz_bits, extents)
            }
        };
        if !admitted {
            effort.refuse(effort::Refusal::Hadamard);
            return None;
        }
        let contradicts = match &self.cells {
            Cells::Compact(cells) => screen::Residue::contradicts_indexed(
                (cells.matrix(), |&entry| I::from_i128(entry)),
                nz_bits,
                extents,
                effort,
            ),
            Cells::Full { matrix, .. } => screen::Residue::contradicts_indexed(
                (matrix, |&entry: &I| entry),
                nz_bits,
                extents,
                effort,
            ),
        };
        match contradicts {
            Ok(false) => Some(()),
            Ok(true) => {
                effort.refuse(effort::Refusal::Contradiction);
                None
            }
            Err(fault) => {
                effort.fail(fault);
                None
            }
        }
    }

    // Every step, in i128 as far as they fit and in I from there.
    fn eliminate(
        &mut self,
        effort: &mut effort::Effort,
        budget: Option<effort::Budget>,
    ) -> Option<()> {
        if let Cells::Compact(cells) = &mut self.cells {
            match cells.eliminate::<I>(self.shape, &mut self.progress, (effort, budget))? {
                compact::End::Finished => return Some(()),
                compact::End::Outgrown => self.widen(),
            }
        }
        self.eliminate_full(effort, budget)
    }

    // The matrix and the last pivot in I, where they were in i128.
    fn widen(&mut self) {
        if let Cells::Compact(cells) = &self.cells {
            self.cells = Cells::Full {
                matrix: cells.matrix().iter().map(|&v| I::from_i128(v)).collect(),
                previous: I::from_i128(cells.previous()),
            };
        }
    }

    // The steps left, in I.
    fn eliminate_full(
        &mut self,
        effort: &mut effort::Effort,
        budget: Option<effort::Budget>,
    ) -> Option<()> {
        let Shape { rows, width, words } = self.shape;
        let columns = width.checked_sub(1)?;
        let Cells::Full { matrix, previous } = &mut self.cells else {
            return None;
        };
        let Progress {
            step: next_step,
            used,
            pivots,
            nz_bits,
        } = &mut self.progress;
        let mut pivot_row = vec![I::ZERO; width];
        let mut piv_bits = vec![0_u64; words];
        for step in *next_step..rows {
            effort::Budget::halt(budget, effort)?;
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
                *next_step = step + 1;
                continue;
            };

            let pivot = *pivot_row.get(column)?;
            let skip_prev = *previous == I::ONE;
            let skip_same = (I::CORRECTION_ONLY || pivot == I::ONE) && pivot == *previous;
            let divisor = integer::Divisor::new(previous)?;
            let col_word = column / 64;
            let col_mask = 1_u64 << (column % 64);
            for (line, line_bits) in matrix
                .chunks_mut(width)
                .zip(nz_bits.chunks_mut(words))
                .skip(step + 1)
            {
                let has_factor = (*line_bits.get(col_word)? & col_mask) != 0;
                let factor = if has_factor {
                    *line.get(column)?
                } else {
                    I::ZERO
                };
                if factor == I::ZERO && pivot == *previous {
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
                            if I::CORRECTION_ONLY && *entry == *previous {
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
                            if I::CORRECTION_ONLY && *entry == *previous {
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
            *previous = pivot;
            *used.get_mut(column)? = true;
            pivots.push((step, column));
            *next_step = step + 1;
        }
        Some(())
    }

    // Forward Bareiss leaves an upper-triangular system on the pivot columns with final
    // determinant `previous`; back-substitution recovers `x_i = previous · common · δ_{col_i}`
    // exactly by Sylvester's identity without updating already-pivoted rows across non-pivot
    // columns.
    fn substitute(&self, effort: &mut effort::Effort) -> Option<Vec<integer::Fraction<I>>> {
        let pivots = &self.progress.pivots;
        let columns = self.shape.width.checked_sub(1)?;
        let previous = match &self.cells {
            Cells::Compact(cells) => I::from_i128(cells.previous()),
            Cells::Full { previous, .. } => *previous,
        };
        let denominator = previous.checked_mul(&self.common)?;
        let mut scaled_x = vec![I::ZERO; pivots.len()];
        for idx in (0..pivots.len()).rev() {
            let &(step, column) = pivots.get(idx)?;
            let rhs = self.entry(step, columns)?;
            let x_val = if idx + 1 == pivots.len() {
                rhs
            } else {
                let mut acc = previous.checked_mul(&rhs)?;
                for (&(_, col_j), &x_j) in
                    pivots.get(idx + 1..)?.iter().zip(scaled_x.get(idx + 1..)?)
                {
                    if x_j == I::ZERO {
                        continue;
                    }
                    let coeff = self.entry(step, col_j)?;
                    if coeff == I::ZERO {
                        continue;
                    }
                    acc = acc.checked_sub(&coeff.checked_mul(&x_j)?)?;
                }
                // A pivot's row is unchanged since its step.
                integer::Division::exact(&acc, &self.entry(step, column)?)?
            };
            *scaled_x.get_mut(idx)? = x_val;
        }
        let mut solution = vec![integer::Fraction::ZERO; columns];
        for (&(_, column), x_val) in pivots.iter().zip(scaled_x) {
            effort.fraction::<I>(1);
            *solution.get_mut(column)? = integer::Fraction::new(x_val, denominator)?;
        }
        Some(solution)
    }

    fn entry(&self, row: usize, column: usize) -> Option<I> {
        let slot = row.checked_mul(self.shape.width)?.checked_add(column)?;
        match &self.cells {
            Cells::Compact(cells) => cells.matrix().get(slot).map(|&entry| I::from_i128(entry)),
            Cells::Full { matrix, .. } => matrix.get(slot).copied(),
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::clock;
    use milp_exact::integer::Integer as _;
    use milp_exact::{integer, vast, wide};

    use crate::bound::{effort, kernel, proof, screen};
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
    fn dense<I: integer::Integer>(size: u32) -> Vec<super::Equation<I>> {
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

    // A solution or none, the effort it took, and the first step taken in I, if one was.
    type Run<I> = (
        Option<Vec<integer::Fraction<I>>>,
        effort::Effort,
        Option<usize>,
    );

    // `solve` past its caps, the matrix in I from the start where `full`.
    fn run<I: integer::Integer>(rows: &[super::Equation<I>], columns: u32, full: bool) -> Run<I> {
        let mut eff = effort::Effort::default();
        let mut widened = None;
        let solution = (|| {
            let mut system = kernel::System::assemble(rows, columns as usize + 1, &mut eff)?;
            if full {
                system.widen();
            }
            if I::CORRECTION_ONLY {
                system.screen(&mut eff)?;
            }
            if let kernel::Cells::Compact(cells) = &mut system.cells {
                if cells.eliminate::<I>(system.shape, &mut system.progress, (&mut eff, None))?
                    == kernel::compact::End::Finished
                {
                    return system.substitute(&mut eff);
                }
                system.widen();
            }
            widened = Some(system.progress.step);
            system.eliminate_full(&mut eff, None)?;
            system.substitute(&mut eff)
        })();
        (solution, eff, widened)
    }

    // The same rows with right-hand sides numerator / denominator in I.
    fn over<I: integer::Integer>(rows: &[RawRow]) -> Vec<super::Equation<I>> {
        rows.iter()
            .map(|(terms, (numerator, denominator))| {
                let rhs =
                    integer::Fraction::new(I::from_i128(*numerator), I::from_i128(*denominator));
                (terms.clone(), rhs.unwrap())
            })
            .collect()
    }

    type RawRow = (Vec<(u32, i64)>, (i128, i128));

    // Both tiers and `solve` itself give one result at one count, at both widths, and the wide one
    // agrees with the 384-bit one wherever that one finds a solution. Returns each width's first
    // step past i128.
    fn agree(rows: &[RawRow], columns: u32) -> [Option<usize>; 2] {
        fn tiers<I: integer::Integer>(
            rows: &[super::Equation<I>],
            columns: u32,
        ) -> (Option<Vec<integer::Fraction<I>>>, Option<usize>) {
            let (compact, compact_effort, widened) = run(rows, columns, false);
            let (full, full_effort, _) = run(rows, columns, true);
            assert_eq!(compact, full);
            assert_eq!(compact_effort, full_effort);
            let mut eff = effort::Effort::default();
            let solved = kernel::solve(rows, columns, (&mut { kernel::LARGEST }, &mut eff));
            assert_eq!(solved, full);
            assert_eq!(eff, full_effort);
            (full, widened)
        }
        let (narrow, narrow_step) = tiers(&over::<wide::Wide>(rows), columns);
        let (wide, wide_step) = tiers(&over::<vast::Vast>(rows), columns);
        if let Some(narrow) = narrow {
            let narrow: Vec<VastFraction> = narrow.into_iter().map(widen_fraction).collect();
            assert_eq!(Some(narrow), wide);
        }
        [narrow_step, wide_step]
    }

    #[test]
    fn a_kernel_outgrowing_i128_midway_goes_on_in_the_wider_integer() {
        // Entries of 35 bits: the first steps fit i128, the later minors do not.
        let rows: Vec<RawRow> = dense::<wide::Wide>(6)
            .into_iter()
            .zip(1..)
            .map(|((terms, _), rhs)| (terms, (rhs, 1)))
            .collect();
        for step in agree(&rows, 6) {
            assert!(step.is_some_and(|step| (1..5).contains(&step)), "{step:?}");
        }
        assert!(run(&over::<wide::Wide>(&rows), 6, false).0.is_some());
        // Two rows of them never leave it.
        let pair: Vec<RawRow> = rows
            .into_iter()
            .take(2)
            .map(|(terms, rhs)| (terms.into_iter().take(2).collect(), rhs))
            .collect();
        assert_eq!(agree(&pair, 2), [None, None]);
    }

    #[test]
    fn right_hand_sides_at_the_ends_of_i128_solve_the_same_in_every_tier() {
        for rhs in [
            i128::MAX,
            -i128::MAX,
            i128::MIN,
            1 << 125,
            -(1 << 124),
            1 << 61,
        ] {
            // One row never takes a product; two take the right-hand side past i128 at once.
            assert_eq!(agree(&[(vec![(0, 3)], (rhs, 1))], 1), [None, None]);
            let rows = [
                (vec![(0, 2), (1, 1)], (rhs, 1)),
                (vec![(0, 5), (1, i64::MAX)], (1, 1)),
                (vec![(0, i64::MIN), (1, -7)], (rhs, 3)),
            ];
            agree(&rows, 2);
            agree(rows.get(..2).unwrap(), 2);
            // The common denominator takes the first right-hand side out of i128 before any step.
            agree(
                &[
                    (vec![(0, 1), (1, 1)], (rhs, 1)),
                    (vec![(0, 1), (1, 2)], (1, 1 << 90)),
                ],
                2,
            );
        }
    }

    #[test]
    fn dependent_rows_and_contradictions_end_the_same_in_every_tier() {
        let big = 1_i64 << 61;
        for last in [(0, 1), (1, 1), (i128::MAX, 1)] {
            let rows = [
                (vec![(0, big), (1, big - 1), (2, 3)], (0, 1)),
                (vec![(0, 1), (1, 1), (2, 1)], (0, 1)),
                (vec![(0, big), (1, big - 1), (2, 3)], last),
                (vec![(0, 2), (1, 2), (2, 2)], (0, 1)),
            ];
            agree(&rows, 3);
            agree(rows.get(1..).unwrap(), 3);
            let consistent = run(&over::<wide::Wide>(&rows), 3, false);
            assert_eq!(consistent.0.is_some(), last.0 == 0);
        }
        // A row with no coefficient at all.
        agree(&[(vec![], (0, 1)), (vec![(1, 4)], (3, 7))], 2);
        agree(&[(vec![(0, 0)], (5, 1)), (vec![(1, 4)], (3, 7))], 2);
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
        let solved = kernel::solve(
            &[
                (vec![(0, 2), (1, 1)], one(3)),
                (vec![(0, 1), (1, 3)], one(4)),
            ],
            2,
            (&mut { kernel::LARGEST }, &mut effort::Effort::default()),
        )
        .unwrap();
        assert_eq!(solved, vec![one(1), one(1)]);

        let contradiction = [
            (vec![(0, 1), (1, 1)], one(1)),
            (vec![(0, 2), (1, 2)], one(3)),
        ];
        assert_eq!(
            kernel::solve(
                &contradiction,
                2,
                (&mut { kernel::LARGEST }, &mut effort::Effort::default())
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
            kernel::solve(&contradiction, 2, (&mut { kernel::LARGEST }, &mut eff)),
            None
        );
        // Two right-hand sides to the common denominator; six entries built and two pivot rows
        // copied of three; one row eliminated over three entries.
        assert_eq!(
            eff.narrow(),
            effort::WidthOps {
                kernel: 3,
                fraction: 2,
                integer: 12,
            }
        );
        assert_eq!(eff.wide(), effort::WidthOps::default());
        assert_eq!(eff.refusal(), Some(effort::Refusal::Contradiction));

        let mut untouched = effort::Effort::default();
        assert_eq!(
            kernel::solve(&contradiction, 2, (&mut 11, &mut untouched)),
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
            kernel::solve(&system, 2, (&mut allowance, &mut effort::Effort::default())),
            None
        );
        assert_eq!(allowance, 11);

        let mut allowance = 20;
        assert_eq!(
            kernel::solve(&system, 2, (&mut allowance, &mut effort::Effort::default())),
            Some(vec![one(1), one(1)])
        );
        assert_eq!(allowance, 8);
    }

    #[test]
    fn a_dense_kernel_past_384_bits_is_solved_only_by_the_correction_only_type() {
        let narrow = kernel::solve(
            &dense::<wide::Wide>(10),
            10,
            (&mut { kernel::LARGEST }, &mut effort::Effort::default()),
        );
        assert_eq!(narrow, None);

        let system = dense::<vast::Vast>(10);
        let solution = kernel::solve(
            &system,
            10,
            (&mut { kernel::LARGEST }, &mut effort::Effort::default()),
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
    fn a_stop_halts_an_elimination_between_steps_with_the_clock_past_it() {
        let system = dense::<vast::Vast>(24);
        let mut whole = effort::Effort::default();
        let solved = kernel::solve(&system, 24, (&mut { kernel::LARGEST }, &mut whole));
        assert!(solved.is_some());

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let full = whole.sub_ticks(counter::Pass::NONE, clk.weights());
        for stop in [full / 8, full / 2, full * 2] {
            let mut frame = clk.push_stop_frame_sub_ticks(stop);
            let budget = effort::Budget::from_clock(frame.clock_mut());
            let mut eff = effort::Effort::default();
            let spending = (&mut { kernel::LARGEST }, &mut eff);
            let halted = kernel::solve_with_budget(&system, 24, spending, budget);
            proof::Proof::record_evaluation_clock(counter::Pass::NONE, &eff, frame.clock_mut());
            if stop > full {
                assert_eq!(halted, solved);
                assert_eq!(eff, whole);
                assert!(!frame.is_expired());
            } else {
                assert_eq!(halted, None);
                assert_eq!(eff.refusal(), Some(effort::Refusal::Allowance));
                assert!(frame.is_expired());
                assert!(frame.elapsed_sub_ticks() < stop + full / 4);
            }
        }
    }

    #[test]
    fn a_kernel_hadamard_puts_past_3584_bits_is_refused_before_its_work_but_charged() {
        let system = dense::<vast::Vast>(56);
        let mut allowance = kernel::LARGEST;
        let mut eff = effort::Effort::default();
        assert_eq!(kernel::solve(&system, 56, (&mut allowance, &mut eff)), None);
        assert_eq!(allowance, kernel::LARGEST - 56 * 56 * 57);
        assert_eq!(eff.refusal(), Some(effort::Refusal::Hadamard));
    }

    // 205 rows over 205 columns and the right-hand side are past the size cap, whatever the
    // allowance left: refused before anything is read, for its size.
    #[test]
    fn a_kernel_past_the_size_cap_is_refused_for_its_size() {
        let system = dense::<wide::Wide>(205);
        let mut eff = effort::Effort::default();
        assert_eq!(
            kernel::solve(&system, 205, (&mut { u64::MAX }, &mut eff)),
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

            match kernel::solve(&system, columns, (&mut { kernel::LARGEST }, &mut effort::Effort::default())) {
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

        // Coefficients and right-hand sides of every size, dependent rows among them, take each
        // route from one that never leaves i128 to one that never fits it.
        #[test]
        fn every_tier_gives_one_solution_at_one_count(
            rows in prop::collection::vec(
                (
                    prop::collection::vec((any::<i64>(), 0_u32..64, any::<bool>()), 6),
                    (any::<i128>(), 0_u32..128, 1_i128..=9),
                ),
                1..7,
            ),
            repeated in any::<bool>(),
        ) {
            let mut rows: Vec<RawRow> = rows
                .into_iter()
                .map(|(values, (rhs, shift, denominator))| {
                    let terms = (0_u32..)
                        .zip(values)
                        .filter(|(_, (_, _, kept))| *kept)
                        .map(|(column, (value, shift, _))| (column, value >> shift))
                        .collect();
                    (terms, (rhs.checked_shr(shift).unwrap_or(0), denominator))
                })
                .collect();
            if repeated {
                rows.push(rows.first().unwrap().clone());
            }
            agree(&rows, 6);
        }

        // The bound read from the lengths alone admits only what the one read from the entries does.
        #[test]
        fn lengths_admit_only_what_the_entries_do(
            entries in prop::collection::vec(any::<i64>(), 1..80),
            shift in 0_u32..64,
            width in 1_usize..9,
        ) {
            let entries: Vec<i64> = entries.iter().map(|entry| entry >> shift).collect();
            let length = entries.iter().map(|e| 64 - e.unsigned_abs().leading_zeros()).max().unwrap();
            let matrix: Vec<wide::Wide> = entries
                .iter()
                .map(|&entry| wide::Wide::from_i128(i128::from(entry)))
                .collect();
            let rows = entries.len().div_ceil(width);
            if screen::Hadamard::admits_lengths::<wide::Wide>(length, rows, width) {
                let mut whole = matrix;
                whole.resize(rows * width, wide::Wide::ZERO);
                prop_assert!(screen::Hadamard::admits(&whole, width));
            }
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

        let sol = kernel::solve(
            &system,
            10,
            (&mut { kernel::LARGEST }, &mut effort::Effort::default()),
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
            kernel::solve(
                &inconsistent,
                10,
                (&mut { kernel::LARGEST }, &mut effort::Effort::default())
            )
            .is_none()
        );
    }
}
