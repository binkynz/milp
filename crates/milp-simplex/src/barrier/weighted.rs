//! The sparse part of the constraint matrix in elimination order, and its weighted products.

use milp_core::index::Key as _;

use super::{kernel, symbolic};
use crate::{session, slot, sparse};

const SITE: &&str = &"barrier::weighted";

/// Columns of `A` with rows renumbered to elimination positions.
#[derive(Clone, Debug)]
pub(super) struct Weighted {
    // Columns hold their rows ascending, so the entries from any row on are a suffix.
    by_column: sparse::Lines<slot::Row, f64>,
    start: Vec<usize>,
    // For each row, its columns and the entry's offset within the column.
    entries: Vec<(u32, u32)>,
}

impl Weighted {
    /// Permutes the columns `kept` marks into the row order of `symbolic`; the others go empty.
    pub(super) fn new(
        by_column: &sparse::Lines<slot::Row, f64>,
        kept: &[bool],
        symbolic: &symbolic::Symbolic,
    ) -> Result<Weighted, session::InvariantError> {
        let mut lines: Vec<Vec<(slot::Row, f64)>> = Vec::with_capacity(kept.len());
        let mut start = vec![0_usize; symbolic.dimension() + 1];
        for (column, &keep) in (0_u32..).zip(kept) {
            let mut line = Vec::new();
            for (row, value) in by_column
                .line(column)
                .into_iter()
                .flatten()
                .filter(|_| keep)
            {
                let at = kernel::at(symbolic.position(), row.slot(), SITE)?;
                *kernel::at_mut(&mut start, at as usize + 1, SITE)? += 1;
                line.push((slot::Row::from_slot(at), value));
            }
            line.sort_unstable_by_key(|&(row, _)| row);
            lines.push(line);
        }

        let mut total = 0;
        for slot in &mut start {
            total += *slot;
            *slot = total;
        }
        let mut next = start.clone();
        let mut entries = vec![(0, 0); total];
        for (column, line) in (0_u32..).zip(&lines) {
            for (offset, &(row, _)) in (0_u32..).zip(line) {
                let slot = kernel::at_mut(&mut next, row.slot(), SITE)?;
                *kernel::at_mut(&mut entries, *slot, SITE)? = (column, offset);
                *slot += 1;
            }
        }

        Ok(Weighted {
            by_column: sparse::Lines::from_lines(lines),
            start,
            entries,
        })
    }

    /// Adds the entries of row `row` of `A W Aᵀ` from the diagonal on into `into`, at the places
    /// `local` gives their columns.
    pub(super) fn scatter(
        &self,
        row: usize,
        weights: &[f64],
        local: &[u32],
        into: &mut [f64],
    ) -> Result<u64, session::InvariantError> {
        let begin = kernel::at(&self.start, row, SITE)?;
        let end = kernel::at(&self.start, row + 1, SITE)?;
        let mut count = 1;
        for &(column, offset) in kernel::span(&self.entries, begin, end, SITE)? {
            let (rows, values) = self
                .by_column
                .line_slices(column)
                .ok_or(session::InvariantError { at: SITE })?;
            let offset = offset as usize;
            let rows = kernel::span(rows, offset, rows.len(), SITE)?;
            let values = kernel::span(values, offset, values.len(), SITE)?;
            let scale = kernel::at(values, 0, SITE)? * kernel::at(weights, column as usize, SITE)?;
            for (other, value) in rows.iter().zip(values) {
                let at = kernel::at(local, other.slot(), SITE)?;
                *kernel::at_mut(into, at as usize, SITE)? += scale * value;
            }
            count += kernel::ops(rows.len());
        }
        Ok(count)
    }
}
