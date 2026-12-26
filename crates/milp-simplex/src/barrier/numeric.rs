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
//! Runs of panels that hold everything below them in the elimination tree can be factored side by
//! side, see [`crew`]. The factor and the work counted come out the same to the bit.
//!
//! # References
//!
//! - Esmond G. Ng, Barry W. Peyton (1993). Block sparse Cholesky algorithms on advanced uniprocessor computers. SIAM Journal on Scientific Computing 14(5):1034-1056.
//! - Anna Altman, Jacek Gondzio (1999). Regularized symmetric indefinite systems in interior point methods for linear and quadratic optimization. Optimization Methods and Software 11(1-4):275-302.

pub(super) mod crew;
mod plan;

use milp_core::clock;
use milp_core::index::Key as _;

use super::coord::PermIdx;
use super::{dense, kernel, lanes, symbolic, weighted};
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
    whole: Store,
    dependent: u32,
}

/// The factor over a run of panels that holds all panels below its own.
#[derive(Clone, Debug)]
struct Store {
    // First panel, column and entry of the run.
    panel: usize,
    column: usize,
    entry: usize,
    // `L` without its unit diagonal, laid out as the symbolic index.
    value: Vec<f64>,
    pivot: Vec<f64>,
    queue: Queue,
    block: Block,
    // Diagonal kinds of the panel being gathered.
    own: Vec<weighted::Diagonal>,
}

/// Finished panels by the panel their next unused row lies in, as linked lists, and how many of
/// their shared rows are already used.
#[derive(Clone, Debug)]
struct Queue {
    head: Vec<u32>,
    link: Vec<u32>,
    used: Vec<usize>,
    // Panels due past the end of the run with the rows used, in the order they got there.
    left: Vec<(usize, usize)>,
}

/// What factoring one panel took and found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Done {
    count: u64,
    dependent: u32,
    finite: bool,
}

/// The matrix to factor.
#[derive(Clone, Copy)]
struct Input<'a> {
    symbolic: &'a symbolic::Symbolic,
    matrix: &'a weighted::Weighted,
    weights: (&'a [f64], f64),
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
        let panels = symbolic.panels().len();

        Factor {
            whole: Store {
                panel: 0,
                column: 0,
                entry: 0,
                value: vec![0.0; symbolic.entries()],
                pivot: vec![1.0; symbolic.dimension()],
                queue: Queue::new(panels),
                block: Block::new(symbolic.dimension()),
                own: Vec::with_capacity(symbolic::PANEL_WIDTH),
            },
            dependent: 0,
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
        weights: (&[f64], f64),
        clock: &mut clock::DetClock,
    ) -> Result<Ended, session::InvariantError> {
        let input = Input {
            symbolic,
            matrix,
            weights,
        };
        self.start();
        for panel in 0..symbolic.panels().len().saturating_sub(1) {
            let done = self.whole.factor(input, panel)?;
            if let Some(ended) = self.book(done, clock) {
                return Ok(ended);
            }
        }
        Ok(Ended::Factored)
    }

    fn start(&mut self) {
        self.dependent = 0;
        self.whole.queue.clear();
    }

    // Counts a panel, and tells if the factorization ends with it.
    fn book(&mut self, done: Done, clock: &mut clock::DetClock) -> Option<Ended> {
        self.dependent += done.dependent;
        done.charge(clock)
    }

    /// Solves `L x = x` in place for every lane.
    pub(super) fn forward<const N: usize>(
        &self,
        symbolic: &symbolic::Symbolic,
        x: &mut [lanes::Lanes<N>],
    ) -> Result<(), session::InvariantError> {
        let mut local = Vec::new();
        for (panel, bounds) in symbolic.panels().windows(2).enumerate() {
            let (begin, end) = columns(bounds)?;
            let below = symbolic.below(panel)?;
            let own = kernel::span(x, begin, end, SITE)?;
            // A lane without an entry here is left as it is, down to the signs of its zeros.
            let live: [bool; N] =
                std::array::from_fn(|at| !lanes::lane(own, at).all(|entry| entry == 0.0));
            if !live.contains(&true) {
                continue;
            }
            let all = !live.contains(&false);
            if let &[entry] = own {
                for (row, &value) in below.iter().zip(self.column(symbolic, begin)?) {
                    let into = kernel::at_mut(x, row.slot(), SITE)?;
                    let less = lanes::minus(*into, lanes::scaled(entry, value));
                    *into = if all { less } else { chosen(live, less, *into) };
                }
                continue;
            }
            // The panel's own entries, then what its columns add to the rows below. Each stored
            // column covers the end of this.
            local.clear();
            local.extend_from_slice(own);
            local.resize(end - begin + below.len(), [0.0; N]);
            for first in (begin..end).step_by(dense::WIDTH) {
                let last = (first + dense::WIDTH).min(end);
                let mut sources: [(&[f64], lanes::Lanes<N>); dense::WIDTH] =
                    [(&[], [0.0; N]); dense::WIDTH];
                for (source, column) in sources.iter_mut().zip(first..last) {
                    let inside = last - 1 - column;
                    let values = self.column(symbolic, column)?;
                    let entry = kernel::at(&local, column - begin, SITE)?;
                    let group = local
                        .get_mut(column + 1 - begin..last - begin)
                        .ok_or(session::InvariantError { at: SITE })?;
                    for (other, &value) in group.iter_mut().zip(values) {
                        *other = lanes::minus(*other, lanes::scaled(entry, value));
                    }
                    *source = (kernel::span(values, inside, values.len(), SITE)?, entry);
                }
                let rest = local
                    .get_mut(last - begin..)
                    .ok_or(session::InvariantError { at: SITE })?;
                let sources = kernel::span(&sources, 0, last - first, SITE)?;
                lanes::subtract(rest, sources)?;
            }
            let (own, added) = local
                .split_at_checked(end - begin)
                .ok_or(session::InvariantError { at: SITE })?;
            let into = x
                .get_mut(begin..end)
                .ok_or(session::InvariantError { at: SITE })?;
            if all {
                into.copy_from_slice(own);
            } else {
                for (into, &own) in into.iter_mut().zip(own) {
                    *into = chosen(live, own, *into);
                }
            }
            for (row, &added) in below.iter().zip(added) {
                let into = kernel::at_mut(x, row.slot(), SITE)?;
                let more = lanes::plus(*into, added);
                *into = if all { more } else { chosen(live, more, *into) };
            }
        }
        Ok(())
    }

    /// Solves `D Lᵀ x = x` in place for every lane.
    pub(super) fn backward<const N: usize>(
        &self,
        symbolic: &symbolic::Symbolic,
        x: &mut [lanes::Lanes<N>],
    ) -> Result<(), session::InvariantError> {
        let mut local = Vec::new();
        for (panel, bounds) in symbolic.panels().windows(2).enumerate().rev() {
            let (begin, end) = columns(bounds)?;
            let below = symbolic.below(panel)?;
            if end - begin == 1 {
                let pivot = kernel::at(&self.whole.pivot, begin, SITE)?;
                let mut own = kernel::at(x, begin, SITE)?.map(|own| own / pivot);
                for (row, &value) in below.iter().zip(self.column(symbolic, begin)?) {
                    let known = kernel::at(x, row.slot(), SITE)?;
                    own = lanes::minus(own, lanes::scaled(known, value));
                }
                *kernel::at_mut(x, begin, SITE)? = own;
                continue;
            }
            local.clear();
            local.extend_from_slice(kernel::span(x, begin, end, SITE)?);
            for row in below {
                local.push(kernel::at(x, row.slot(), SITE)?);
            }
            for column in (begin..end).rev() {
                let (head, after) = local
                    .split_at_mut_checked(column + 1 - begin)
                    .ok_or(session::InvariantError { at: SITE })?;
                let known = lanes::dot(self.column(symbolic, column)?, after);
                let pivot = kernel::at(&self.whole.pivot, column, SITE)?;
                let own = kernel::at_mut(head, column - begin, SITE)?;
                *own = lanes::minus(own.map(|own| own / pivot), known);
            }
            x.get_mut(begin..end)
                .ok_or(session::InvariantError { at: SITE })?
                .copy_from_slice(kernel::span(&local, 0, end - begin, SITE)?);
        }
        Ok(())
    }

    fn column(
        &self,
        symbolic: &symbolic::Symbolic,
        column: usize,
    ) -> Result<&[f64], session::InvariantError> {
        let (begin, end) = symbolic.bounds(column)?;

        kernel::span(&self.whole.value, begin, end, SITE)
    }
}

impl Done {
    // Counts the panel, and tells if a factorization ends with it.
    fn charge(self, clock: &mut clock::DetClock) -> Option<Ended> {
        kernel::Step::Factor.charge(clock, self.count);
        if !self.finite {
            return Some(Ended::Overflow);
        }
        clock.is_frame_expired().then_some(Ended::Expired)
    }
}

impl Queue {
    fn new(panels: usize) -> Queue {
        Queue {
            head: vec![NONE; panels],
            link: vec![NONE; panels],
            used: vec![0; panels],
            left: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.head.fill(NONE);
        self.left.clear();
    }
}

impl Store {
    // Factors `panel` once all panels of the run before it are.
    fn factor(&mut self, input: Input<'_>, panel: usize) -> Result<Done, session::InvariantError> {
        let symbolic = input.symbolic;
        let begin = kernel::at(symbolic.panels(), panel, SITE)?;
        let end = kernel::at(symbolic.panels(), panel + 1, SITE)?;
        let mut done = Done {
            count: self.block.open(symbolic.below(panel)?, begin, end)?,
            dependent: 0,
            finite: false,
        };
        self.own.clear();
        for column in begin..end {
            let (local, entries) = self.block.column_mut(column - begin)?;
            let at = kernel::narrow(column, SITE).map(PermIdx::from_slot)?;
            let (diagonal, steps) = input.matrix.scatter(at, input.weights, local, entries)?;
            self.own.push(diagonal);
            done.count += steps;
        }

        done.count += self.subtract_earlier(symbolic, panel, end)?;
        self.eliminate(symbolic, &mut done)?;
        self.enlist(symbolic, panel, 0)?;
        Ok(done)
    }

    // Subtracts from the open block the products of every finished panel that reaches into it.
    fn subtract_earlier(
        &mut self,
        symbolic: &symbolic::Symbolic,
        panel: usize,
        end: usize,
    ) -> Result<u64, session::InvariantError> {
        let mut count = 0;
        let mut earlier = kernel::at(&self.queue.head, panel - self.panel, SITE)?;
        while earlier != NONE {
            let slot = earlier as usize;
            let following = kernel::at(&self.queue.link, slot - self.panel, SITE)?;
            let used = kernel::at(&self.queue.used, slot - self.panel, SITE)?;
            let columns = kernel::at(symbolic.panels(), slot, SITE)?
                ..kernel::at(symbolic.panels(), slot + 1, SITE)?;
            let below = symbolic.below(slot)?;
            let rows = kernel::span(below, used, below.len(), SITE)?;
            let inside = rows.partition_point(|row| row.slot() < end);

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
        let Store {
            column: before,
            entry,
            value,
            pivot,
            block,
            ..
        } = self;
        let reach = block.target.len();
        let tail = |column: usize| -> Result<dense::Weighted<'_>, session::InvariantError> {
            let (_, end) = symbolic.bounds(column)?;
            let end = end - *entry;
            let begin = end
                .checked_sub(reach)
                .ok_or(session::InvariantError { at: SITE })?;

            Ok((
                kernel::span(value, begin, end, SITE)?,
                kernel::at(pivot, column - *before, SITE)?,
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

        Ok(dense::update_steps(count, reach, inside))
    }

    // Eliminates the open block and stores its columns, up to a pivot that is not finite or zero.
    fn eliminate(
        &mut self,
        symbolic: &symbolic::Symbolic,
        done: &mut Done,
    ) -> Result<(), session::InvariantError> {
        for at in 0..self.own.len() {
            let own = kernel::at(&self.own, at, SITE)?;
            let column = self.block.begin + at - self.column;
            let pivots = kernel::span(&self.pivot, column - at, column, SITE)?;
            done.count += self.block.reduce(at, pivots)?;
            let mut pivot = self.block.diagonal(at)?;
            if !pivot.is_finite() {
                return Ok(());
            }
            match own {
                weighted::Diagonal::Column(most) => pivot = pivot.min(most),
                weighted::Diagonal::Coupled(whole) => {
                    let floor = COUPLED * whole;
                    if floor > 0.0 {
                        pivot = pivot.max(floor);
                    } else if pivot <= 0.0 {
                        pivot = DEPENDENT_PIVOT;
                        done.dependent += 1;
                    }
                }
                weighted::Diagonal::Row(whole) => {
                    if pivot <= whole * DEPENDENT || pivot <= 0.0 {
                        pivot = DEPENDENT_PIVOT;
                        done.dependent += 1;
                    }
                }
            }
            if !pivot.is_finite() || pivot == 0.0 {
                return Ok(());
            }
            *kernel::at_mut(&mut self.pivot, column, SITE)? = pivot;
            done.count += self.block.divide(at, pivot)?;

            let (begin, end) = symbolic.bounds(self.block.begin + at)?;
            let stored = self
                .value
                .get_mut(begin - self.entry..end - self.entry)
                .ok_or(session::InvariantError { at: SITE })?;
            let gathered = self.block.below(at)?;
            if stored.len() != gathered.len() {
                return Err(session::InvariantError { at: SITE });
            }
            stored.copy_from_slice(gathered);
        }
        done.finite = true;
        Ok(())
    }

    // Queues `panel` at its shared row number `used`, if it has one.
    fn enlist(
        &mut self,
        symbolic: &symbolic::Symbolic,
        panel: usize,
        used: usize,
    ) -> Result<(), session::InvariantError> {
        let Some(&row) = symbolic.below(panel)?.get(used) else {
            return Ok(());
        };
        let owner = symbolic.owner(row)? as usize;
        let Some(head) = self.queue.head.get_mut(owner - self.panel) else {
            self.queue.left.push((panel, used));
            return Ok(());
        };
        let own = panel - self.panel;
        *kernel::at_mut(&mut self.queue.used, own, SITE)? = used;
        *kernel::at_mut(&mut self.queue.link, own, SITE)? =
            std::mem::replace(head, kernel::narrow(panel, SITE)?);
        Ok(())
    }
}

// The lanes of `new` that are `live`, and those of `old` that are not.
fn chosen<const N: usize>(
    live: [bool; N],
    mut new: lanes::Lanes<N>,
    old: lanes::Lanes<N>,
) -> lanes::Lanes<N> {
    for ((new, old), live) in new.iter_mut().zip(old).zip(live) {
        if !live {
            *new = old;
        }
    }
    new
}

// First column of a panel and the column after its last.
fn columns(bounds: &[usize]) -> Result<(usize, usize), session::InvariantError> {
    match bounds {
        &[begin, end] => Ok((begin, end)),
        _ => Err(session::InvariantError { at: SITE }),
    }
}

impl Block {
    fn new(dimension: usize) -> Block {
        Block {
            local: vec![0; dimension],
            ..Block::default()
        }
    }

    // Starts the block of columns `begin..end` with the rows `below` them, all zero.
    fn open(
        &mut self,
        below: &[PermIdx],
        begin: usize,
        end: usize,
    ) -> Result<u64, session::InvariantError> {
        self.begin = begin;
        self.width = end - begin;
        self.height = self.width + below.len();
        self.entries.clear();
        self.entries.resize(self.width * self.height, 0.0);

        for (at, row) in (0_u32..).zip(begin..end) {
            *kernel::at_mut(&mut self.local, row, SITE)? = at;
        }
        for (at, row) in (self.width..).zip(below) {
            *kernel::at_mut(&mut self.local, row.slot(), SITE)? = kernel::narrow(at, SITE)?;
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
    fn aim(&mut self, rows: &[PermIdx]) -> Result<(), session::InvariantError> {
        self.target.clear();
        for row in rows {
            self.target.push(kernel::at(&self.local, row.slot(), SITE)?);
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

    use crate::barrier::coord::{ColIdx, EqIdx};
    use crate::barrier::{fixture, graph, lanes, numeric, problem, symbolic, weighted};
    use crate::sparse;

    struct System {
        by_column: sparse::Lines<EqIdx, f64>,
        by_row: sparse::Lines<ColIdx, f64>,
        weights: Vec<f64>,
        symbolic: symbolic::Symbolic,
        factor: numeric::Factor,
    }

    impl System {
        fn new(lines: Vec<Vec<(EqIdx, f64)>>, rows: u32, weights: Vec<f64>) -> System {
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
            let (single, _) = inner.as_chunks_mut::<1>();
            self.factor.forward(&self.symbolic, single).unwrap();
            self.factor.backward(&self.symbolic, single).unwrap();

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
        let lines: Vec<Vec<(EqIdx, f64)>> = (0..3 * rows)
            .map(|column| {
                let mut covered = vec![column % rows];
                covered.extend((1..per_column).map(|_| rng.gen_range(0..rows)));
                covered.sort_unstable();
                covered.dedup();
                covered
                    .into_iter()
                    .map(|row| (EqIdx::from_slot(row), rng.gen_range(-2.0..2.0)))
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

    // Right-hand sides with entries everywhere, at the end alone, and nowhere but for the signs of
    // their zeros, so that lanes differ in the panels they skip.
    #[test]
    fn systems_solved_side_by_side_come_out_as_on_their_own_to_the_bit() {
        for (rows, per_column) in [(1, 1), (65, 65), (200, 2), (300, 3), (300, 40)] {
            let mut system = random(rows, per_column, u64::from(rows));
            assert_eq!(system.refactor(0.5), numeric::Ended::Factored);
            let full: Vec<f64> = (0..rows)
                .map(|row| f64::from(row % 5) / 3.0 - 0.7)
                .collect();
            let late: Vec<f64> = (0..rows)
                .map(|row| if row + 3 < rows { -0.0 } else { 1.1 })
                .collect();
            let none = vec![-0.0; rows as usize];
            let solved = |x: &mut [[f64; 1]]| {
                system.factor.forward(&system.symbolic, x).unwrap();
                system.factor.backward(&system.symbolic, x).unwrap();
            };
            for (left, right) in [
                (&full, &late),
                (&late, &full),
                (&none, &late),
                (&full, &full),
            ] {
                let mut both: Vec<[f64; 2]> =
                    left.iter().zip(right).map(|(&a, &b)| [a, b]).collect();
                system.factor.forward(&system.symbolic, &mut both).unwrap();
                system.factor.backward(&system.symbolic, &mut both).unwrap();
                for (lane, own) in [left, right].into_iter().enumerate() {
                    let mut alone = own.clone();
                    solved(alone.as_chunks_mut::<1>().0);
                    let found: Vec<u64> = lanes::lane(&both, lane).map(f64::to_bits).collect();
                    let known: Vec<u64> = alone.into_iter().map(f64::to_bits).collect();
                    assert_eq!(found, known, "{rows} rows, {per_column} each, lane {lane}");
                }
            }
        }
    }

    #[test]
    fn a_dependent_row_is_counted_and_its_solution_entry_stays_put() {
        let row = EqIdx::from_slot;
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
