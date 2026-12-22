//! Left-looking sparse `L D Lᵀ` of the weighted normal equations with pivot regularization.
//!
//! Columns are gathered a panel at a time into a dense block over the panel's rows. Every earlier
//! panel reaching into it is subtracted four columns to a pass, then the block is eliminated.
//!
//! A pivot that cancels to rounding level marks a dependent row: it is replaced by a huge value,
//! which sets that row's multiplier step to zero instead of amplifying noise.
//!
//! # References
//!
//! - Esmond G. Ng, Barry W. Peyton (1993). Block sparse Cholesky algorithms on advanced uniprocessor computers. SIAM Journal on Scientific Computing 14(5):1034-1056.
//! - Anna Altman, Jacek Gondzio (1999). Regularized symmetric indefinite systems in interior point methods for linear and quadratic optimization. Optimization Methods and Software 11(1-4):275-302.

use milp_core::clock;

use super::{kernel, symbolic, weighted};
use crate::session;

const SITE: &str = "barrier::numeric";
const NONE: u32 = u32::MAX;

// Relative level a pivot may cancel to before its row counts as dependent.
const DEPENDENT: f64 = 1e-13;
const DEPENDENT_PIVOT: f64 = 1e64;

/// Numeric factor over a fixed [`symbolic::Symbolic`] pattern.
#[derive(Clone, Debug)]
pub(super) struct Factor {
    // `L` without its unit diagonal, laid out as the symbolic index.
    value: Vec<f64>,
    pivot: Vec<f64>,
    dependent: u32,
    block: Block,
    // Finished panels whose next unused row lies in a given panel, as linked lists, and how many
    // of their shared rows are already used.
    head: Vec<u32>,
    link: Vec<u32>,
    used: Vec<usize>,
}

/// Dense scratch for the panel being gathered: its own rows first, then the rows below.
#[derive(Clone, Debug, Default)]
struct Block {
    begin: usize,
    width: usize,
    height: usize,
    entries: Vec<f64>,
    // Block row of every matrix row in the panel's pattern; stale elsewhere.
    local: Vec<u32>,
    // Block rows of the panel being subtracted.
    target: Vec<u32>,
}

/// How a numeric factorization ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ended {
    Factored,
    /// An entry or pivot left the finite range.
    Overflow,
    /// The clock frame expired part-way; the factor is unusable.
    Expired,
}

impl Factor {
    pub(super) fn new(symbolic: &symbolic::Symbolic) -> Factor {
        let dimension = symbolic.dimension();
        let panels = symbolic.panels().len();

        Factor {
            value: vec![0.0; symbolic.entries()],
            pivot: vec![1.0; dimension],
            dependent: 0,
            block: Block {
                local: vec![0; dimension],
                ..Block::default()
            },
            head: vec![NONE; panels],
            link: vec![NONE; panels],
            used: vec![0; panels],
        }
    }

    /// Rows the last factorization found dependent.
    pub(super) fn dependent(&self) -> u32 {
        self.dependent
    }

    pub(super) fn pivots(&self) -> &[f64] {
        &self.pivot
    }

    /// Factors `A diag(weights) Aᵀ + diag(shifts)`, the shifts in elimination order.
    pub(super) fn refactor(
        &mut self,
        symbolic: &symbolic::Symbolic,
        matrix: &weighted::Weighted,
        weights: &[f64],
        shifts: &[f64],
        clock: &mut clock::DetClock,
    ) -> Result<Ended, session::InvariantError> {
        self.dependent = 0;
        self.head.fill(NONE);
        for (panel, bounds) in symbolic.panels().windows(2).enumerate() {
            let &[begin, end] = bounds else {
                return Err(session::InvariantError { at: SITE });
            };
            let mut count = self.block.open(symbolic, begin, end)?;
            for column in begin..end {
                let (local, entries) = self.block.column_mut(column - begin)?;
                count += matrix.scatter(column, weights, local, entries)?;
                *kernel::at_mut(entries, column - begin, SITE)? +=
                    kernel::at(shifts, column, SITE)?;
            }
            let own = (0..end - begin)
                .map(|at| self.block.diagonal(at))
                .collect::<Result<Vec<f64>, _>>()?;

            count += self.subtract_earlier(symbolic, panel, end)?;
            let finite = self.eliminate(symbolic, &own, &mut count)?;
            self.enlist(symbolic, panel, 0)?;

            clock.record(clock::CounterFamily::Factorisation, count);
            if !finite {
                return Ok(Ended::Overflow);
            }
            if clock.is_frame_expired() {
                return Ok(Ended::Expired);
            }
        }
        Ok(Ended::Factored)
    }

    // Subtracts from the open block the products of every finished panel that reaches into it.
    fn subtract_earlier(
        &mut self,
        symbolic: &symbolic::Symbolic,
        panel: usize,
        end: usize,
    ) -> Result<u64, session::InvariantError> {
        let mut count = 0;
        let mut earlier = kernel::at(&self.head, panel, SITE)?;
        while earlier != NONE {
            let slot = earlier as usize;
            let following = kernel::at(&self.link, slot, SITE)?;
            let used = kernel::at(&self.used, slot, SITE)?;
            let columns = kernel::at(symbolic.panels(), slot, SITE)?
                ..kernel::at(symbolic.panels(), slot + 1, SITE)?;
            let (first, last) = symbolic.bounds(columns.end - 1)?;
            let rows = kernel::span(symbolic.index(), first + used, last, SITE)?;
            let inside = rows.partition_point(|&row| (row as usize) < end);

            self.block.aim(rows)?;
            count += self.subtract(symbolic, columns, inside)?;
            self.enlist(symbolic, slot, used + inside)?;
            earlier = following;
        }
        Ok(count)
    }

    // Subtracts the products of `columns`, whose last entries cover the aimed rows, from the block
    // columns the first `inside` of those rows name.
    fn subtract(
        &mut self,
        symbolic: &symbolic::Symbolic,
        columns: std::ops::Range<usize>,
        inside: usize,
    ) -> Result<u64, session::InvariantError> {
        let Factor {
            value,
            pivot,
            block,
            ..
        } = self;
        let reach = block.target.len();
        let tail = |column: usize| -> Result<(&[f64], f64), session::InvariantError> {
            let (_, end) = symbolic.bounds(column)?;
            let begin = end
                .checked_sub(reach)
                .ok_or(session::InvariantError { at: SITE })?;

            Ok((
                kernel::span(value, begin, end, SITE)?,
                kernel::at(pivot, column, SITE)?,
            ))
        };

        // Work is charged per pass over the rows, not per column in it.
        let passes = kernel::ops(columns.len().div_ceil(4));
        let mut column = columns.start;
        while column < columns.end {
            let taken = (columns.end - column).min(4);
            let first = tail(column)?;
            // Missing columns of a last short group reuse the first one with weight zero.
            let or_none = |offset: usize| {
                if offset < taken {
                    tail(column + offset)
                } else {
                    Ok((first.0, 0.0))
                }
            };
            block.subtract([first, or_none(1)?, or_none(2)?, or_none(3)?], inside)?;
            column += taken;
        }
        let area = kernel::ops(reach) * kernel::ops(inside);
        Ok(passes * (area - kernel::ops(inside) * kernel::ops(inside.saturating_sub(1)) / 2))
    }

    // Eliminates the open block and stores its columns; `false` if a pivot is not finite.
    fn eliminate(
        &mut self,
        symbolic: &symbolic::Symbolic,
        own: &[f64],
        count: &mut u64,
    ) -> Result<bool, session::InvariantError> {
        for (at, &own) in own.iter().enumerate() {
            let mut pivot = self.block.diagonal(at)?;
            if !pivot.is_finite() {
                return Ok(false);
            }
            if pivot <= own * DEPENDENT || pivot <= 0.0 {
                pivot = DEPENDENT_PIVOT;
                self.dependent += 1;
            }
            let column = self.block.begin + at;
            *kernel::at_mut(&mut self.pivot, column, SITE)? = pivot;
            *count += self.block.eliminate(at, pivot)?;

            let (begin, end) = symbolic.bounds(column)?;
            let stored = self
                .value
                .get_mut(begin..end)
                .ok_or(session::InvariantError { at: SITE })?;
            let gathered = self.block.below(at)?;
            if stored.len() != gathered.len() {
                return Err(session::InvariantError { at: SITE });
            }
            stored.copy_from_slice(gathered);
        }
        Ok(true)
    }

    // Queues `panel` at its shared row number `used`, if it has one.
    fn enlist(
        &mut self,
        symbolic: &symbolic::Symbolic,
        panel: usize,
        used: usize,
    ) -> Result<(), session::InvariantError> {
        let last = kernel::at(symbolic.panels(), panel + 1, SITE)? - 1;
        let (begin, end) = symbolic.bounds(last)?;
        if begin + used >= end {
            return Ok(());
        }
        let row = kernel::at(symbolic.index(), begin + used, SITE)?;
        *kernel::at_mut(&mut self.used, panel, SITE)? = used;
        let owner = symbolic.owner(row as usize)? as usize;
        let head = kernel::at_mut(&mut self.head, owner, SITE)?;
        *kernel::at_mut(&mut self.link, panel, SITE)? =
            std::mem::replace(head, kernel::narrow(panel, SITE)?);
        Ok(())
    }

    /// Solves `L x = x` in place, in elimination order.
    pub(super) fn forward(
        &self,
        symbolic: &symbolic::Symbolic,
        x: &mut [f64],
    ) -> Result<(), session::InvariantError> {
        for column in 0..symbolic.dimension() {
            let own = kernel::at(x, column, SITE)?;
            if own == 0.0 {
                continue;
            }
            let (begin, end) = symbolic.bounds(column)?;
            let rows = kernel::span(symbolic.index(), begin, end, SITE)?;
            for (&row, value) in rows
                .iter()
                .zip(kernel::span(&self.value, begin, end, SITE)?)
            {
                *kernel::at_mut(x, row as usize, SITE)? -= own * value;
            }
        }
        Ok(())
    }

    /// Solves `D Lᵀ x = x` in place, in elimination order.
    pub(super) fn backward(
        &self,
        symbolic: &symbolic::Symbolic,
        x: &mut [f64],
    ) -> Result<(), session::InvariantError> {
        for column in (0..symbolic.dimension()).rev() {
            let (begin, end) = symbolic.bounds(column)?;
            let rows = kernel::span(symbolic.index(), begin, end, SITE)?;
            let mut own = kernel::at(x, column, SITE)? / kernel::at(&self.pivot, column, SITE)?;
            for (&row, value) in rows
                .iter()
                .zip(kernel::span(&self.value, begin, end, SITE)?)
            {
                own -= value * kernel::at(x, row as usize, SITE)?;
            }
            *kernel::at_mut(x, column, SITE)? = own;
        }
        Ok(())
    }
}

impl Block {
    // Starts the block of columns `begin..end`, all zero.
    fn open(
        &mut self,
        symbolic: &symbolic::Symbolic,
        begin: usize,
        end: usize,
    ) -> Result<u64, session::InvariantError> {
        let (first, last) = symbolic.bounds(end - 1)?;
        let below = kernel::span(symbolic.index(), first, last, SITE)?;
        self.begin = begin;
        self.width = end - begin;
        self.height = self.width + below.len();
        self.entries.clear();
        self.entries.resize(self.width * self.height, 0.0);

        for (at, row) in (0_u32..).zip(begin..end) {
            *kernel::at_mut(&mut self.local, row, SITE)? = at;
        }
        for (at, &row) in (self.width..).zip(below) {
            *kernel::at_mut(&mut self.local, row as usize, SITE)? = kernel::narrow(at, SITE)?;
        }
        Ok(kernel::ops(self.height))
    }

    // The row map with one column to fill through it.
    fn column_mut(&mut self, at: usize) -> Result<(&[u32], &mut [f64]), session::InvariantError> {
        let entries = self
            .entries
            .get_mut(at * self.height..(at + 1) * self.height)
            .ok_or(session::InvariantError { at: SITE })?;

        Ok((&self.local, entries))
    }

    fn below(&self, at: usize) -> Result<&[f64], session::InvariantError> {
        kernel::span(
            &self.entries,
            at * self.height + at + 1,
            (at + 1) * self.height,
            SITE,
        )
    }

    fn diagonal(&self, at: usize) -> Result<f64, session::InvariantError> {
        kernel::at(&self.entries, at * self.height + at, SITE)
    }

    // Translates `rows` to block rows for the next subtractions.
    fn aim(&mut self, rows: &[u32]) -> Result<(), session::InvariantError> {
        self.target.clear();
        for &row in rows {
            self.target
                .push(kernel::at(&self.local, row as usize, SITE)?);
        }
        Ok(())
    }

    // Subtracts four weighted columns over the aimed rows from the first `inside` of them.
    fn subtract(
        &mut self,
        sources: [(&[f64], f64); 4],
        inside: usize,
    ) -> Result<(), session::InvariantError> {
        let [(a, by_a), (b, by_b), (c, by_c), (d, by_d)] = sources;
        for at in 0..inside {
            let target = kernel::span(&self.target, at, self.target.len(), SITE)?;
            let (a, b) = (rest(a, at)?, rest(b, at)?);
            let (c, d) = (rest(c, at)?, rest(d, at)?);
            let lead = |values: &[f64], by: f64| Ok(kernel::at(values, 0, SITE)? * by);
            let (by_a, by_b) = (lead(a, by_a)?, lead(b, by_b)?);
            let (by_c, by_d) = (lead(c, by_c)?, lead(d, by_d)?);
            let first = kernel::at(target, 0, SITE)? as usize;
            let last = kernel::at(target, target.len() - 1, SITE)? as usize;

            let column = self
                .entries
                .get_mut(first * self.height..(first + 1) * self.height)
                .ok_or(session::InvariantError { at: SITE })?;
            let sources = a.iter().zip(b).zip(c.iter().zip(d));
            if last - first + 1 == target.len() {
                let run = column
                    .get_mut(first..=last)
                    .ok_or(session::InvariantError { at: SITE })?;
                for (entry, ((a, b), (c, d))) in run.iter_mut().zip(sources) {
                    *entry -= (by_a * a + by_b * b) + (by_c * c + by_d * d);
                }
            } else {
                for (&row, ((a, b), (c, d))) in target.iter().zip(sources) {
                    *kernel::at_mut(column, row as usize, SITE)? -=
                        (by_a * a + by_b * b) + (by_c * c + by_d * d);
                }
            }
        }
        Ok(())
    }

    // Divides column `at` by its pivot and removes it from the block columns after it.
    fn eliminate(&mut self, at: usize, pivot: f64) -> Result<u64, session::InvariantError> {
        let (done, rest) = self
            .entries
            .split_at_mut_checked((at + 1) * self.height)
            .ok_or(session::InvariantError { at: SITE })?;
        let own = done
            .get_mut(at * self.height + at + 1..)
            .ok_or(session::InvariantError { at: SITE })?;
        for entry in own.iter_mut() {
            *entry /= pivot;
        }
        let mut count = kernel::ops(own.len());
        for (after, column) in (0_usize..).zip(rest.chunks_exact_mut(self.height)) {
            let tail = own
                .get(after..)
                .ok_or(session::InvariantError { at: SITE })?;
            let scale = kernel::at(tail, 0, SITE)? * pivot;
            let entries = column
                .get_mut(at + 1 + after..)
                .ok_or(session::InvariantError { at: SITE })?;
            for (entry, value) in entries.iter_mut().zip(tail) {
                *entry -= scale * value;
            }
            count += kernel::ops(tail.len());
        }
        Ok(count)
    }
}

fn rest(values: &[f64], from: usize) -> Result<&[f64], session::InvariantError> {
    values
        .get(from..)
        .ok_or(session::InvariantError { at: SITE })
}

#[cfg(test)]
mod tests {
    use rand::{Rng as _, SeedableRng as _};

    use milp_core::index::Key as _;

    use crate::barrier::{fixture, graph, numeric, order, problem, symbolic, weighted};
    use crate::{slot, sparse};

    struct System {
        by_column: sparse::Lines<slot::Row, f64>,
        by_row: sparse::Lines<slot::Var, f64>,
        weights: Vec<f64>,
        symbolic: symbolic::Symbolic,
        factor: numeric::Factor,
    }

    impl System {
        fn new(lines: Vec<Vec<(slot::Row, f64)>>, rows: u32, weights: Vec<f64>) -> System {
            let mut clock = fixture::clock();
            let by_column = sparse::Lines::from_lines(lines);
            let by_row = by_column.transposed(rows);
            let kept = vec![true; weights.len()];
            let graph = graph::Graph::normal(&by_row, &by_column, &kept, &mut clock)
                .unwrap()
                .unwrap();
            let order = order::minimum_degree(&graph, &mut clock).unwrap().unwrap();
            let symbolic = symbolic::Symbolic::analyse(&graph, &order, &mut clock)
                .unwrap()
                .unwrap();

            System {
                factor: numeric::Factor::new(&symbolic),
                by_column,
                by_row,
                weights,
                symbolic,
            }
        }

        fn refactor(&mut self, shift: f64) -> numeric::Ended {
            let kept = vec![true; self.weights.len()];
            let matrix = weighted::Weighted::new(&self.by_column, &kept, &self.symbolic).unwrap();
            let shifts = vec![shift; self.symbolic.dimension()];

            self.factor
                .refactor(
                    &self.symbolic,
                    &matrix,
                    &self.weights,
                    &shifts,
                    &mut fixture::clock(),
                )
                .unwrap()
        }

        fn solve(&self, rhs: &[f64]) -> Vec<f64> {
            let order = self.symbolic.order();
            let mut inner = fixture::picked(rhs, order);
            self.factor.forward(&self.symbolic, &mut inner).unwrap();
            self.factor.backward(&self.symbolic, &mut inner).unwrap();

            fixture::picked(&inner, self.symbolic.position())
        }

        fn product(&self, y: &[f64], shift: f64) -> Vec<f64> {
            let mut inner = problem::gather(&self.by_column, y).unwrap();
            for (entry, weight) in inner.iter_mut().zip(&self.weights) {
                *entry *= weight;
            }
            let outer = problem::gather(&self.by_row, &inner).unwrap();

            outer
                .iter()
                .zip(y)
                .map(|(entry, y)| entry + shift * y)
                .collect()
        }
    }

    fn random(rows: u32, per_column: u32, seed: u64) -> System {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let lines: Vec<Vec<(slot::Row, f64)>> = (0..3 * rows)
            .map(|column| {
                let mut covered = vec![column % rows];
                covered.extend((1..per_column).map(|_| rng.gen_range(0..rows)));
                covered.sort_unstable();
                covered.dedup();
                covered
                    .into_iter()
                    .map(|row| (slot::Row::from_slot(row), rng.gen_range(-2.0..2.0)))
                    .collect()
            })
            .collect();
        let weights = lines.iter().map(|_| rng.gen_range(0.1..10.0)).collect();

        System::new(lines, rows, weights)
    }

    // Sizes on both sides of the panel width, sparse to completely dense.
    #[test]
    fn solving_with_the_factor_inverts_the_weighted_product() {
        for (rows, per_column) in [
            (1, 1),
            (7, 2),
            (63, 63),
            (64, 64),
            (65, 65),
            (200, 3),
            (300, 40),
        ] {
            for shift in [0.0, 0.5] {
                let mut system = random(rows, per_column, u64::from(rows));
                assert_eq!(system.refactor(shift), numeric::Ended::Factored);
                let rhs: Vec<f64> = (0..rows).map(|row| f64::from(row % 5) - 2.0).collect();
                let back = system.product(&system.solve(&rhs), shift);
                let error = back
                    .iter()
                    .zip(&rhs)
                    .fold(0.0, |most: f64, (a, b)| most.max((a - b).abs()));

                assert!(error < 1e-8, "{rows} rows, {per_column} each: {error}");
                assert_eq!(system.factor.dependent(), 0);
            }
        }
    }

    #[test]
    fn a_dependent_row_is_counted_and_its_solution_entry_stays_put() {
        let row = slot::Row::from_slot;
        let lines = vec![
            vec![(row(0), 1.0), (row(1), 1.0)],
            vec![(row(0), 2.0), (row(1), 2.0)],
            vec![(row(2), 1.0)],
        ];
        let mut system = System::new(lines, 3, vec![1.0, 1.0, 4.0]);

        assert_eq!(system.refactor(0.0), numeric::Ended::Factored);
        assert_eq!(system.factor.dependent(), 1);
        let y = system.solve(&[5.0, 5.0, 8.0]);
        let &[first, second, alone] = y.as_slice() else {
            panic!("{y:?}");
        };
        assert_eq!((first + second, alone), (1.0, 2.0));
        assert!(first.abs().min(second.abs()) < 1e-60, "{y:?}");
    }

    #[test]
    fn infinite_weights_and_expired_frames_are_reported() {
        let mut system = random(20, 3, 1);
        *system.weights.first_mut().unwrap() = f64::INFINITY;
        assert_eq!(system.refactor(0.0), numeric::Ended::Overflow);

        let system = random(20, 3, 1);
        let kept = vec![true; system.weights.len()];
        let matrix = weighted::Weighted::new(&system.by_column, &kept, &system.symbolic).unwrap();
        let mut clock = fixture::clock();
        let mut frame = clock.push_frame_sub_ticks(1);
        let ended = numeric::Factor::new(&system.symbolic).refactor(
            &system.symbolic,
            &matrix,
            &system.weights,
            &[0.0; 20],
            frame.clock_mut(),
        );
        assert_eq!(ended, Ok(numeric::Ended::Expired));
    }
}
