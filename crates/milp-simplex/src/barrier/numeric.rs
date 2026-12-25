//! Left-looking sparse `L D Lᵀ` of the weighted normal equations with pivot regularization.
//!
//! Columns are gathered a panel at a time into a dense block over the panel's rows. Every earlier
//! panel reaching into it is subtracted several columns to a pass, then the block is eliminated.
//! Substitution goes panel by panel too, over the entries it touches gathered side by side.
//!
//! A pivot that cancels to rounding level marks a dependent row: it is replaced by a huge value,
//! which sets that row's multiplier step to zero instead of amplifying noise. A row
//! coupled to a column left out of the normal equations is lifted instead, since the two together
//! have regular pivots.
//!
//! # References
//!
//! - Esmond G. Ng, Barry W. Peyton (1993). Block sparse Cholesky algorithms on advanced uniprocessor computers. SIAM Journal on Scientific Computing 14(5):1034-1056.
//! - Anna Altman, Jacek Gondzio (1999). Regularized symmetric indefinite systems in interior point methods for linear and quadratic optimization. Optimization Methods and Software 11(1-4):275-302.

use milp_core::clock;

use super::{dense, kernel, symbolic, weighted};
use crate::session;

const SITE: &&str = &"barrier::numeric";
const NONE: u32 = u32::MAX;

// Relative level a pivot may cancel to before its row counts as dependent.
const DEPENDENT: f64 = 1e-13;
const DEPENDENT_PIVOT: f64 = 1e64;
// Relative level the pivot of a coupled row is lifted to. A lower one lets rounding drown the
// weights of the columns it is coupled to, a higher one takes the solves more steps to undo.
const COUPLED: f64 = 1e-13;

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
    // Per-panel diagonal kinds reused across refactorizations.
    own: Vec<weighted::Diagonal>,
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
    // One target column's products, before they are spread over the block.
    product: Vec<f64>,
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
            own: Vec::with_capacity(symbolic::PANEL_WIDTH),
        }
    }

    /// Rows the last factorization found dependent.
    pub(super) fn dependent(&self) -> u32 {
        self.dependent
    }

    /// Factors `matrix` under `weights`, with `shift` on the diagonal of every row.
    pub(super) fn refactor(
        &mut self,
        symbolic: &symbolic::Symbolic,
        matrix: &weighted::Weighted,
        (weights, shift): (&[f64], f64),
        clock: &mut clock::DetClock,
    ) -> Result<Ended, session::InvariantError> {
        self.dependent = 0;
        self.head.fill(NONE);
        for (panel, bounds) in symbolic.panels().windows(2).enumerate() {
            let &[begin, end] = bounds else {
                return Err(session::InvariantError { at: SITE });
            };
            let mut count = self.block.open(symbolic, begin, end)?;
            self.own.clear();
            for column in begin..end {
                let (local, entries) = self.block.column_mut(column - begin)?;
                let (diagonal, steps) = matrix.scatter(column, (weights, shift), local, entries)?;
                self.own.push(diagonal);
                count += steps;
            }

            count += self.subtract_earlier(symbolic, panel, end)?;
            let finite = self.eliminate(symbolic, &mut count)?;
            self.enlist(symbolic, panel, 0)?;

            kernel::Step::Factor.charge(clock, count);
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
        let tail = |column: usize| -> Result<dense::Weighted<'_>, session::InvariantError> {
            let (_, end) = symbolic.bounds(column)?;
            let begin = end
                .checked_sub(reach)
                .ok_or(session::InvariantError { at: SITE })?;

            Ok((
                kernel::span(value, begin, end, SITE)?,
                kernel::at(pivot, column, SITE)?,
            ))
        };
        let count = columns.len();
        if count == 1 {
            block.subtract(&[tail(columns.start)?], inside)?;
        } else {
            let mut sources: [dense::Weighted<'_>; symbolic::PANEL_WIDTH] =
                [(&[], 0.0); symbolic::PANEL_WIDTH];
            for (source, column) in sources.iter_mut().zip(columns) {
                *source = tail(column)?;
            }
            block.subtract(kernel::span(&sources, 0, count, SITE)?, inside)?;
        }

        let (rows, targets) = (kernel::ops(reach), kernel::ops(inside));
        let above = targets.saturating_mul(targets.saturating_sub(1)) / 2;
        let covered = rows.saturating_mul(targets).saturating_sub(above);
        Ok(dense::steps(count, targets, covered))
    }

    // Eliminates the open block and stores its columns; `false` if a pivot is not finite or zero.
    fn eliminate(
        &mut self,
        symbolic: &symbolic::Symbolic,
        count: &mut u64,
    ) -> Result<bool, session::InvariantError> {
        for at in 0..self.own.len() {
            let own = kernel::at(&self.own, at, SITE)?;
            let finished = self.block.begin..self.block.begin + at;
            let pivots = kernel::span(&self.pivot, finished.start, finished.end, SITE)?;
            *count += self.block.reduce(at, pivots)?;
            let mut pivot = self.block.diagonal(at)?;
            if !pivot.is_finite() {
                return Ok(false);
            }
            match own {
                weighted::Diagonal::Column(most) => pivot = pivot.min(most),
                weighted::Diagonal::Coupled(whole) => {
                    let floor = COUPLED * whole;
                    if floor > 0.0 {
                        pivot = pivot.max(floor);
                    } else if pivot <= 0.0 {
                        pivot = DEPENDENT_PIVOT;
                        self.dependent += 1;
                    }
                }
                weighted::Diagonal::Row(whole) => {
                    if pivot <= whole * DEPENDENT || pivot <= 0.0 {
                        pivot = DEPENDENT_PIVOT;
                        self.dependent += 1;
                    }
                }
            }
            if !pivot.is_finite() || pivot == 0.0 {
                return Ok(false);
            }
            let column = self.block.begin + at;
            *kernel::at_mut(&mut self.pivot, column, SITE)? = pivot;
            *count += self.block.divide(at, pivot)?;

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

    /// Solves `L x = x` in place using caller-provided `local` scratch.
    pub(super) fn forward(
        &self,
        symbolic: &symbolic::Symbolic,
        x: &mut [f64],
        local: &mut Vec<f64>,
    ) -> Result<(), session::InvariantError> {
        for bounds in symbolic.panels().windows(2) {
            let (begin, end, below) = shape(symbolic, bounds)?;
            let own = kernel::span(x, begin, end, SITE)?;
            if own.iter().all(|&entry| entry == 0.0) {
                continue;
            }
            if let &[entry] = own {
                for (&row, value) in below.iter().zip(self.column(symbolic, begin)?) {
                    *kernel::at_mut(x, row as usize, SITE)? -= entry * value;
                }
                continue;
            }
            // The panel's own entries, then what its columns add to the rows below. Each stored
            // column covers the end of this.
            local.clear();
            local.extend_from_slice(own);
            local.resize(end - begin + below.len(), 0.0);
            for first in (begin..end).step_by(dense::WIDTH) {
                let last = (first + dense::WIDTH).min(end);
                let mut sources: [dense::Weighted<'_>; dense::WIDTH] = [(&[], 0.0); dense::WIDTH];
                for (source, column) in sources.iter_mut().zip(first..last) {
                    let inside = last - 1 - column;
                    let values = self.column(symbolic, column)?;
                    let entry = kernel::at(local, column - begin, SITE)?;
                    let group = local
                        .get_mut(column + 1 - begin..last - begin)
                        .ok_or(session::InvariantError { at: SITE })?;
                    for (other, value) in group.iter_mut().zip(values) {
                        *other -= entry * value;
                    }
                    *source = (kernel::span(values, inside, values.len(), SITE)?, entry);
                }
                let rest = local
                    .get_mut(last - begin..)
                    .ok_or(session::InvariantError { at: SITE })?;
                let sources = kernel::span(&sources, 0, last - first, SITE)?;
                dense::subtract(rest, sources, 0, false)?;
            }
            let (own, added) = local
                .split_at_checked(end - begin)
                .ok_or(session::InvariantError { at: SITE })?;
            x.get_mut(begin..end)
                .ok_or(session::InvariantError { at: SITE })?
                .copy_from_slice(own);
            for (&row, added) in below.iter().zip(added) {
                *kernel::at_mut(x, row as usize, SITE)? += added;
            }
        }
        Ok(())
    }

    /// Solves `D Lᵀ x = x` in place using caller-provided `local` scratch.
    pub(super) fn backward(
        &self,
        symbolic: &symbolic::Symbolic,
        x: &mut [f64],
        local: &mut Vec<f64>,
    ) -> Result<(), session::InvariantError> {
        for bounds in symbolic.panels().windows(2).rev() {
            let (begin, end, below) = shape(symbolic, bounds)?;
            if end - begin == 1 {
                let mut own = kernel::at(x, begin, SITE)? / kernel::at(&self.pivot, begin, SITE)?;
                for (&row, value) in below.iter().zip(self.column(symbolic, begin)?) {
                    own -= value * kernel::at(x, row as usize, SITE)?;
                }
                *kernel::at_mut(x, begin, SITE)? = own;
                continue;
            }
            local.clear();
            local.extend_from_slice(kernel::span(x, begin, end, SITE)?);
            for &row in below {
                local.push(kernel::at(x, row as usize, SITE)?);
            }
            for column in (begin..end).rev() {
                let (head, after) = local
                    .split_at_mut_checked(column + 1 - begin)
                    .ok_or(session::InvariantError { at: SITE })?;
                let known = dense::dot(self.column(symbolic, column)?, after);
                let pivot = kernel::at(&self.pivot, column, SITE)?;
                let own = kernel::at_mut(head, column - begin, SITE)?;
                *own = *own / pivot - known;
            }
            x.get_mut(begin..end)
                .ok_or(session::InvariantError { at: SITE })?
                .copy_from_slice(kernel::span(local, 0, end - begin, SITE)?);
        }
        Ok(())
    }

    fn column(
        &self,
        symbolic: &symbolic::Symbolic,
        column: usize,
    ) -> Result<&[f64], session::InvariantError> {
        let (begin, end) = symbolic.bounds(column)?;

        kernel::span(&self.value, begin, end, SITE)
    }
}

// First column of a panel, the column after its last, and its rows below them.
fn shape<'a>(
    symbolic: &'a symbolic::Symbolic,
    bounds: &[usize],
) -> Result<(usize, usize, &'a [u32]), session::InvariantError> {
    let &[begin, end] = bounds else {
        return Err(session::InvariantError { at: SITE });
    };
    let (first, last) = symbolic.bounds(end - 1)?;

    Ok((
        begin,
        end,
        kernel::span(symbolic.index(), first, last, SITE)?,
    ))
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

    // Subtracts the weighted `sources` over the aimed rows from the first `inside` of them.
    fn subtract(
        &mut self,
        sources: &[dense::Weighted<'_>],
        inside: usize,
    ) -> Result<(), session::InvariantError> {
        if let &[(values, pivot)] = sources {
            for at in 0..inside {
                let target = kernel::span(&self.target, at, self.target.len(), SITE)?;
                let first = kernel::at(target, 0, SITE)? as usize;
                let column = self
                    .entries
                    .get_mut(first * self.height..(first + 1) * self.height)
                    .ok_or(session::InvariantError { at: SITE })?;
                let values = kernel::span(values, at, values.len(), SITE)?;
                let scale = kernel::at(values, 0, SITE)? * pivot;
                for (&row, value) in target.iter().zip(values) {
                    *kernel::at_mut(column, row as usize, SITE)? -= scale * value;
                }
            }
            return Ok(());
        }
        dense::subtract_block(
            &mut self.entries,
            self.height,
            &self.target,
            inside,
            sources,
            &mut self.product,
        )
    }

    // Removes the block columns before `at`, whose pivots are given, from column `at`.
    fn reduce(&mut self, at: usize, pivots: &[f64]) -> Result<u64, session::InvariantError> {
        let (done, rest) = self
            .entries
            .split_at_mut_checked(at * self.height)
            .ok_or(session::InvariantError { at: SITE })?;
        let own = rest
            .get_mut(at..self.height)
            .ok_or(session::InvariantError { at: SITE })?;
        let groups = done.chunks(dense::WIDTH * self.height);
        for (columns, pivots) in groups.zip(pivots.chunks(dense::WIDTH)) {
            let mut sources: [dense::Weighted<'_>; dense::WIDTH] = [(&[], 0.0); dense::WIDTH];
            let finished = columns.chunks_exact(self.height).zip(pivots);
            for (source, (column, &pivot)) in sources.iter_mut().zip(finished) {
                *source = (column, pivot);
            }
            let sources = kernel::span(&sources, 0, pivots.len(), SITE)?;
            dense::subtract(own, sources, at, true)?;
        }

        Ok(dense::steps(at, 1, kernel::ops(own.len())))
    }

    // Divides what column `at` holds below its diagonal by its pivot.
    fn divide(&mut self, at: usize, pivot: f64) -> Result<u64, session::InvariantError> {
        let own = self
            .entries
            .get_mut(at * self.height + at + 1..(at + 1) * self.height)
            .ok_or(session::InvariantError { at: SITE })?;
        for entry in own.iter_mut() {
            *entry /= pivot;
        }
        Ok(kernel::ops(own.len()))
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use rand::{Rng as _, SeedableRng as _};

    use milp_core::index::Key as _;

    use crate::barrier::{fixture, graph, numeric, problem, symbolic, weighted};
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
            let order = fixture::order(&graph, &mut clock);
            let symbolic = fixture::symbolic(&graph, &order, &mut clock);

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

            self.factor
                .refactor(
                    &self.symbolic,
                    &matrix,
                    (&self.weights, shift),
                    &mut fixture::clock(),
                )
                .unwrap()
        }

        fn solve(&self, rhs: &[f64]) -> Vec<f64> {
            let order = self.symbolic.order();
            let mut inner = fixture::picked(rhs, order);
            let mut local = Vec::new();
            self.factor
                .forward(&self.symbolic, &mut inner, &mut local)
                .unwrap();
            self.factor
                .backward(&self.symbolic, &mut inner, &mut local)
                .unwrap();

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
            (&system.weights, 0.0),
            frame.clock_mut(),
        );
        assert_eq!(ended, Ok(numeric::Ended::Expired));
    }

    // Solves with the matrix whose columns are `matrix` by dense elimination without pivoting.
    fn dense_solve(mut matrix: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Vec<f64> {
        for at in 0..rhs.len() {
            let own = matrix.get(at).unwrap().clone();
            let (pivot, entry) = (*own.get(at).unwrap(), *rhs.get(at).unwrap());
            // The matrix is symmetric, so its column holds the multipliers of the row as well.
            for (row, value) in own.iter().enumerate().skip(at + 1) {
                *rhs.get_mut(row).unwrap() -= value / pivot * entry;
                let line = matrix.get_mut(row).unwrap();
                for (into, from) in line.iter_mut().zip(&own).skip(at) {
                    *into -= value / pivot * from;
                }
            }
        }
        for at in (0..rhs.len()).rev() {
            let line = matrix.get(at).unwrap().iter().zip(&rhs).skip(at + 1);
            let known: f64 = line.map(|(a, b)| a * b).sum();
            let own = rhs.get_mut(at).unwrap();
            *own = (*own - known) / matrix.get(at).unwrap().get(at).unwrap();
        }
        rhs
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(64))]

        #[test]
        fn a_solve_agrees_with_dense_elimination(
            rows in 1_u32..90,
            per_column in 1_u32..8,
            seed in any::<u64>(),
        ) {
            const SHIFT: f64 = 0.5;
            let mut system = random(rows, per_column, seed);
            prop_assert_eq!(system.refactor(SHIFT), numeric::Ended::Factored);
            let unit = |at: u32| -> Vec<f64> {
                (0..rows).map(|row| f64::from(u8::from(row == at))).collect()
            };
            let matrix = (0..rows)
                .map(|at| system.product(&unit(at), SHIFT))
                .collect();
            let rhs: Vec<f64> = (0..rows).map(|row| f64::from(row % 7) - 3.0).collect();
            let expected = dense_solve(matrix, rhs.clone());

            for (own, other) in system.solve(&rhs).iter().zip(&expected) {
                prop_assert!((own - other).abs() < 1e-9 * (1.0 + other.abs()), "{own} {other}");
            }
        }
    }
}
