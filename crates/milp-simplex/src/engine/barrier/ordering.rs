//! Deterministic fill-reducing elimination orders for `A D A^T`.
//!
//! Every column of `A` induces a clique among the rows it touches, so the elimination
//! graph is held as a cover of cliques and never formed explicitly. Eliminating a row
//! merges the cliques that contain it into one. Degrees are the usual approximate upper
//! bounds from the quotient-graph minimum-degree method, and ties break on row index.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::{BitSet, IndexVec, define_index_id};
use milp_core::sparse::Matrix;
use milp_core::util::{u32_to_usize, usize_to_u64};

use super::standard::{StdCol, StdRow};
use crate::counter::{RunControl, StopKind};
use crate::error::Error;
#[cfg(test)]
use crate::error::TableKind;

/// Minimum column nonzeros before a column may be classified as dense.
pub(super) const DENSE_COL_MIN_NNZ: usize = 32;

define_index_id! {
    /// Pivot position in the elimination order.
    pub(crate) struct Step;
}

define_index_id! {
    /// Clique of the quotient graph.
    struct Clique;
}

/// Bijection between standard-form rows and pivot steps.
#[derive(Clone, Debug)]
pub(crate) struct Elimination {
    steps: IndexVec<Step, StdRow>,
    ranks: IndexVec<StdRow, Step>,
}

impl Elimination {
    /// Returns the identity order over `row_count` rows.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CapacityExceeded`] when `row_count` exceeds `u32::MAX`.
    #[cfg(test)]
    pub(crate) fn natural(row_count: usize) -> Result<Elimination, Error> {
        let count = TableKind::BarrierRows.checked_len(row_count)?;
        Elimination::from_steps(IndexVec::try_from_iter((0..count).map(StdRow::new))?)
    }

    /// Returns `true` when a column with `col_nnz` entries over `row_count` rows would
    /// cause quadratic clique blowup in the sparse normal-equation graph.
    pub(super) fn is_dense_column(col_nnz: usize, row_count: usize) -> bool {
        col_nnz >= DENSE_COL_MIN_NNZ
            && col_nnz.saturating_mul(col_nnz) > row_count.saturating_mul(4)
    }

    /// Computes a minimum-degree order for the pattern of `A D A^T`.
    ///
    /// Dense columns are excluded from the clique cover and identical column cliques are
    /// deduplicated. Work is charged and stop conditions are polled per column and pivot.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on inconsistent matrix indices.
    pub(crate) fn minimum_degree(
        matrix: &Matrix<StdRow, StdCol, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<StopKind, Elimination>, Error> {
        let row_count = u32_to_usize(matrix.row_count());
        if row_count == 0 {
            return Ok(ControlFlow::Continue(Elimination {
                steps: IndexVec::new(),
                ranks: IndexVec::new(),
            }));
        }
        if matrix.col_count() == 0 {
            return Elimination::from_steps(IndexVec::try_from_iter(
                (0..matrix.row_count()).map(StdRow::new),
            )?)
            .map(ControlFlow::Continue);
        }
        match QuotientGraph::new(matrix, control)? {
            ControlFlow::Continue(graph) => graph.eliminate(control),
            ControlFlow::Break(stop) => Ok(ControlFlow::Break(stop)),
        }
    }

    fn from_steps(steps: IndexVec<Step, StdRow>) -> Result<Elimination, Error> {
        let mut ranks = IndexVec::with_capacity(steps.len());
        ranks.fill(steps.len(), Step::new(0));
        for (step, &row) in steps.iter() {
            *ranks.get_checked_mut(row)? = step;
        }
        Ok(Elimination { steps, ranks })
    }

    /// Returns the row eliminated at each step.
    pub(crate) const fn steps(&self) -> &IndexVec<Step, StdRow> {
        &self.steps
    }

    /// Returns the step at which each row is eliminated.
    pub(crate) const fn ranks(&self) -> &IndexVec<StdRow, Step> {
        &self.ranks
    }
}

/// Clique cover of the not-yet-eliminated rows.
#[derive(Debug)]
struct QuotientGraph {
    cliques: IndexVec<Clique, Vec<StdRow>>,
    member_of: IndexVec<StdRow, Vec<Clique>>,
    degrees: IndexVec<StdRow, usize>,
    queue: BTreeSet<(usize, StdRow)>,
    marked: BitSet<StdRow>,
    /// Operations not yet charged.
    ops: u64,
}

impl QuotientGraph {
    fn new(
        matrix: &Matrix<StdRow, StdCol, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<StopKind, QuotientGraph>, Error> {
        let row_count = u32_to_usize(matrix.row_count());
        let mut graph = QuotientGraph {
            cliques: IndexVec::new(),
            member_of: IndexVec::try_from_iter((0..row_count).map(|_| Vec::new()))?,
            degrees: IndexVec::try_from_iter((0..row_count).map(|_| 0))?,
            queue: BTreeSet::new(),
            marked: BitSet::new(matrix.row_count()),
            ops: 0,
        };
        let mut seen: BTreeSet<Cow<'_, [StdRow]>> = BTreeSet::new();
        for col in (0..matrix.col_count()).map(StdCol::new) {
            let (rows, _) = matrix.col(col).ok_or(Error::DimensionMismatch)?;
            if rows.len() < 2 || Elimination::is_dense_column(rows.len(), row_count) {
                continue;
            }
            graph.ops += usize_to_u64(rows.len());
            let canonical = Self::canonical_clique(rows);
            if canonical.len() >= 2
                && !Elimination::is_dense_column(canonical.len(), row_count)
                && seen.insert(canonical.clone())
            {
                let clique = graph.cliques.push(canonical.into_owned())?;
                let members = graph.cliques.get(clique).ok_or(Error::DimensionMismatch)?;
                let added = members.len() - 1;
                for &row in members {
                    graph
                        .member_of
                        .get_mut(row)
                        .ok_or(Error::DimensionMismatch)?
                        .push(clique);
                    *graph.degrees.get_checked_mut(row)? += added;
                }
            }
            if let Some(stop) = graph.checkpoint(control) {
                return Ok(ControlFlow::Break(stop));
            }
        }
        let cap = graph.degrees.len().saturating_sub(1);
        for (row, degree) in graph.degrees.iter_mut() {
            *degree = (*degree).min(cap);
            graph.queue.insert((*degree, row));
        }
        Ok(ControlFlow::Continue(graph))
    }

    /// Returns a strictly ascending, duplicate-free view of `rows`, borrowing when possible.
    fn canonical_clique(rows: &[StdRow]) -> Cow<'_, [StdRow]> {
        if rows.windows(2).all(|pair| match pair {
            [left, right] => left < right,
            _ => true,
        }) {
            Cow::Borrowed(rows)
        } else {
            let mut sorted = rows.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            Cow::Owned(sorted)
        }
    }

    /// Charges the operations accumulated since the last call and polls for a stop.
    fn checkpoint(&mut self, control: &mut RunControl<'_>) -> Option<StopKind> {
        let ops = Ops::new(std::mem::take(&mut self.ops));
        let _ = control.record(CounterFamily::Factorisation, ops);
        control.stop_reason()
    }

    fn eliminate(
        mut self,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<StopKind, Elimination>, Error> {
        let mut steps: IndexVec<Step, StdRow> = IndexVec::with_capacity(self.degrees.len());
        while let Some((_, pivot)) = self.queue.pop_first() {
            let _ = steps.push(pivot)?;
            let front = self.merge_front(pivot)?;
            if front.len() == self.queue.len() {
                // The remaining rows form one clique, so every order gives the same fill.
                for row in front {
                    let _ = steps.push(row)?;
                }
                break;
            }
            self.update_degrees(front)?;
            if let Some(stop) = self.checkpoint(control) {
                return Ok(ControlFlow::Break(stop));
            }
        }
        if let Some(stop) = self.checkpoint(control) {
            return Ok(ControlFlow::Break(stop));
        }
        Elimination::from_steps(steps).map(ControlFlow::Continue)
    }

    /// Unions every clique containing `pivot`, dissolving them, and returns the
    /// remaining members in ascending order.
    fn merge_front(&mut self, pivot: StdRow) -> Result<Vec<StdRow>, Error> {
        let owned = std::mem::take(
            self.member_of
                .get_mut(pivot)
                .ok_or(Error::DimensionMismatch)?,
        );
        let mut front: Vec<StdRow> = Vec::new();
        self.marked.insert(pivot);
        for clique in owned {
            let members = std::mem::take(
                self.cliques
                    .get_mut(clique)
                    .ok_or(Error::DimensionMismatch)?,
            );
            self.ops += usize_to_u64(members.len());
            front.extend(members.into_iter().filter(|&row| self.marked.insert(row)));
        }
        self.marked.remove(pivot);
        for &row in &front {
            self.marked.remove(row);
        }
        front.sort_unstable();
        Ok(front)
    }

    /// Installs `front` as a new clique and refreshes the degrees of its members.
    fn update_degrees(&mut self, front: Vec<StdRow>) -> Result<(), Error> {
        let mut touched: Vec<Clique> = Vec::new();
        for &row in &front {
            let owned = self
                .member_of
                .get_mut(row)
                .ok_or(Error::DimensionMismatch)?;
            self.ops += usize_to_u64(owned.len());
            // Dissolved cliques are empty and drop out here.
            owned.retain(|&clique| {
                self.cliques
                    .get(clique)
                    .is_some_and(|members| !members.is_empty())
            });
            touched.extend_from_slice(owned);
        }
        // Each occurrence in `touched` is one member of the clique inside the front.
        touched.sort_unstable();
        let mut outside: Vec<(Clique, usize)> = Vec::new();
        for run in touched.chunk_by(|a, b| a == b) {
            let Some(&clique) = run.first() else {
                continue;
            };
            let members = self
                .cliques
                .get_mut(clique)
                .ok_or(Error::DimensionMismatch)?;
            let rest = members
                .len()
                .checked_sub(run.len())
                .ok_or(Error::DimensionMismatch)?;
            if rest == 0 {
                // Covered by the new clique, so it no longer carries information.
                members.clear();
            }
            outside.push((clique, rest));
        }
        self.ops += usize_to_u64(touched.len());

        let inner = front.len().saturating_sub(1);
        let cap = self.queue.len().saturating_sub(1);
        let created = self.cliques.push(front)?;
        let front = self.cliques.get(created).ok_or(Error::DimensionMismatch)?;
        for &row in front {
            let owned = self
                .member_of
                .get_mut(row)
                .ok_or(Error::DimensionMismatch)?;
            let mut degree = inner;
            let mut kept: Vec<Clique> = Vec::with_capacity(owned.len() + 1);
            for &clique in owned.iter() {
                let found = outside
                    .binary_search_by_key(&clique, |&(key, _)| key)
                    .map_err(|_| Error::DimensionMismatch)?;
                let &(_, rest) = outside.get(found).ok_or(Error::DimensionMismatch)?;
                if rest > 0 {
                    degree = degree.saturating_add(rest);
                    kept.push(clique);
                }
            }
            kept.push(created);
            *owned = kept;
            let slot = self.degrees.get_checked_mut(row)?;
            let next = degree.min(slot.saturating_add(inner)).min(cap);
            self.queue.remove(&(*slot, row));
            self.queue.insert((next, row));
            *slot = next;
        }
        Ok(())
    }
}
