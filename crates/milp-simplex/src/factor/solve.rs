//! Hyper-sparse FTRAN (`B x = b`) and BTRAN (`B^T y = c`) triangular solves.
//!
//! Solves with `L`, `U`, and `U^T` follow Gilbert and Peierls: an iterative depth-first
//! search finds the steps a triangular solve can reach from the right-hand side, and
//! arithmetic then runs over those steps in topological order. `L` has no row-wise copy
//! to search, so [`Reach::lower_transpose`] scans the column headers of `L` instead: its
//! arithmetic is sparse, but the scan is linear in the highest marked step. When the
//! reach exceeds `dim / DENSE_REACH_DIVISOR`, the remaining work runs as dense sweeps.
//!
//! # References
//!
//! - J. R. Gilbert and T. Peierls (1988), "Sparse partial pivoting in time proportional
//!   to arithmetic operations", *SIAM Journal on Scientific and Statistical Computing*.

use milp_core::index::{IndexVec, Key};
use milp_core::sparse::Scattered;
use milp_core::util::u32_to_usize;

use super::{Factorization, RowEta};
use crate::error::Error;
use crate::slot::{self, Position, Row};

/// Sparse solves fall back to dense sweeps once `reach * DENSE_REACH_DIVISOR > dim`.
const DENSE_REACH_DIVISOR: usize = 10;

/// Off-diagonal entries of one triangular factor, doubling as its dependency graph.
type Edges = IndexVec<Position, Vec<(Position, f64)>>;

/// Reusable buffers of the depth-first search in [`Reach::search`].
#[derive(Default)]
struct Search<'e> {
    /// Reached steps, in topological order once a search completes.
    order: Vec<Position>,
    /// Open steps with their unvisited children.
    stack: Vec<(Position, std::slice::Iter<'e, (Position, f64)>)>,
}

/// Steps touched by a sparse solve, with their values held in `work`.
///
/// `marks` borrows the caller's output buffer, keyed by raw step index until
/// [`Reach::emit`] replaces it with the solution. Values of unmarked steps are never
/// read, so `work` needs no clearing before a solve.
struct Reach<'a, K> {
    marks: &'a mut Scattered<K>,
    work: &'a mut IndexVec<Position, f64>,
    limit: usize,
}

impl<'a, K: Key> Reach<'a, K> {
    fn new(marks: &'a mut Scattered<K>, work: &'a mut IndexVec<Position, f64>) -> Reach<'a, K> {
        let limit = work.len() / DENSE_REACH_DIVISOR;
        Reach { marks, work, limit }
    }

    fn is_marked(&self, step: Position) -> bool {
        self.marks.is_marked(K::from_index(step.get()))
    }

    fn is_dense(&self) -> bool {
        self.marks.touched_count() > self.limit
    }

    /// Marks `step` with value zero, returning `false` if it was already marked.
    fn enter(&mut self, step: Position) -> Result<bool, Error> {
        if self.is_marked(step) {
            return Ok(false);
        }
        self.marks.set(K::from_index(step.get()), 0.0)?;
        *self.work.get_mut(step).ok_or(Error::DimensionMismatch)? = 0.0;
        Ok(true)
    }

    /// Marks every step reachable from `seeds` along `edges` and loads the seed values.
    ///
    /// Leaves the reach in `search.order`, or returns `false` once it exceeds the density limit.
    fn search<'e>(
        &mut self,
        seeds: &[(Position, f64)],
        edges: &'e Edges,
        search: &mut Search<'e>,
    ) -> Result<bool, Error> {
        let Search { order, stack } = search;
        order.clear();
        stack.clear();
        self.marks.clear();
        if seeds.len() > self.limit {
            return Ok(false);
        }
        for &(seed, _) in seeds {
            if !self.enter(seed)? {
                continue;
            }
            let children = edges.get(seed).ok_or(Error::DimensionMismatch)?;
            stack.push((seed, children.iter()));
            while let Some((step, children)) = stack.last_mut() {
                let Some(&(child, _)) = children.next() else {
                    order.push(*step);
                    let _ = stack.pop();
                    continue;
                };
                if self.enter(child)? {
                    if self.is_dense() {
                        return Ok(false);
                    }
                    let next = edges.get(child).ok_or(Error::DimensionMismatch)?;
                    stack.push((child, next.iter()));
                }
            }
        }
        order.reverse();
        for &(seed, val) in seeds {
            *self.work.get_mut(seed).ok_or(Error::DimensionMismatch)? = val;
        }
        Ok(true)
    }

    /// Substitutes along `order`, scaling by `diag_inv` unless the diagonal is unit.
    fn eliminate(
        &mut self,
        order: &[Position],
        edges: &Edges,
        diag_inv: Option<&IndexVec<Position, f64>>,
    ) -> Result<(), Error> {
        for &step in order {
            let slot_val = self.work.get_mut(step).ok_or(Error::DimensionMismatch)?;
            if *slot_val == 0.0 {
                continue;
            }
            if let Some(table) = diag_inv {
                *slot_val *= table.get(step).ok_or(Error::DimensionMismatch)?;
            }
            let val = *slot_val;
            for &(child, mult) in edges.get(step).ok_or(Error::DimensionMismatch)? {
                *self.work.get_mut(child).ok_or(Error::DimensionMismatch)? -= mult * val;
            }
        }
        Ok(())
    }

    /// Applies `E * w`, extending the reach to the eta target when it fills in.
    fn eta_forward(&mut self, eta: &RowEta) -> Result<(), Error> {
        let delta = self.marked_dot(eta.entries());
        self.subtract(eta.target(), delta)
    }

    /// Applies `E^T * w`, extending the reach to the eta sources when they fill in.
    fn eta_transpose(&mut self, eta: &RowEta) -> Result<(), Error> {
        if !self.is_marked(eta.target()) {
            return Ok(());
        }
        let val = self.work.get(eta.target()).copied().unwrap_or(0.0);
        if val == 0.0 {
            return Ok(());
        }
        for &(source, mult) in eta.entries() {
            self.subtract(source, mult * val)?;
        }
        Ok(())
    }

    /// Solves with `L^T`, extending the reach as steps fill in.
    ///
    /// This is a scan rather than a reach search: `L` is stored by column only, so every
    /// header in `lower_cols` below the highest marked step is visited, in descending
    /// order. Each column must be sorted ascending by [`Position`], as factorization
    /// leaves it, so that its first and last entries bound its span. A column whose span
    /// misses the reach costs `O(1)`; any other costs its entry count.
    ///
    /// Returns `Some(end)` if the reach is or becomes dense. Columns `end..` are then
    /// solved already, and only the columns below `end` remain for a dense sweep.
    fn lower_transpose(&mut self, lower_cols: &Edges) -> Result<Option<usize>, Error> {
        if self.is_dense() {
            return Ok(Some(lower_cols.len()));
        }
        let marked = self.marks.touched().iter().map(|key| key.index());
        let Some((mut low, high)) = marked.fold(None, |span: Option<(usize, usize)>, idx| {
            Some(span.map_or((idx, idx), |(lo, hi)| (lo.min(idx), hi.max(idx))))
        }) else {
            return Ok(None);
        };
        let candidates = lower_cols.as_slice().get(..high).unwrap_or(&[]);
        for (idx, entries) in candidates.iter().enumerate().rev() {
            let (Some((first, _)), Some((last, _))) = (entries.first(), entries.last()) else {
                continue;
            };
            if first.index() > high || last.index() < low {
                continue;
            }
            let delta = self.marked_dot(entries);
            if delta != 0.0 {
                let step = slot::key_from_usize::<Position>("factor.steps", idx)?;
                self.subtract(step, delta)?;
                if self.is_dense() {
                    return Ok(Some(idx));
                }
                low = low.min(idx);
            }
        }
        Ok(None)
    }

    fn marked_dot(&self, entries: &[(Position, f64)]) -> f64 {
        let mut acc = 0.0_f64;
        for &(step, mult) in entries {
            if self.is_marked(step)
                && let Some(&val) = self.work.get(step)
                && val != 0.0
            {
                acc += mult * val;
            }
        }
        acc
    }

    fn subtract(&mut self, step: Position, delta: f64) -> Result<(), Error> {
        if delta != 0.0 {
            let _ = self.enter(step)?;
            *self.work.get_mut(step).ok_or(Error::DimensionMismatch)? -= delta;
        }
        Ok(())
    }

    /// Returns the marked steps holding nonzero values.
    fn nonzeros(&self) -> Vec<(Position, f64)> {
        let mut out = Vec::with_capacity(self.marks.touched_count());
        for key in self.marks.touched() {
            let step = Position::new(key.get());
            if let Some(&val) = self.work.get(step)
                && val != 0.0
            {
                out.push((step, val));
            }
        }
        out
    }

    /// Resets `work` to exactly `seeds` so dense sweeps can take over.
    fn densify(&mut self, seeds: &[(Position, f64)]) -> Result<(), Error> {
        self.marks.clear();
        self.work.fill(self.work.len(), 0.0);
        for &(step, val) in seeds {
            *self.work.get_mut(step).ok_or(Error::DimensionMismatch)? = val;
        }
        Ok(())
    }

    /// Moves values at `steps` through `perm` into the output buffer, zeroing `work`.
    fn emit(
        self,
        steps: impl Iterator<Item = Position>,
        perm: &IndexVec<Position, K>,
        zero_tol: f64,
        stage: &'static str,
    ) -> Result<(), Error> {
        self.marks.clear();
        for step in steps {
            let slot_val = self.work.get_mut(step).ok_or(Error::DimensionMismatch)?;
            let val = std::mem::take(slot_val);
            if !val.is_finite() {
                return Err(Error::NumericalFailure { stage });
            }
            if val.abs().total_cmp(&zero_tol).is_le() {
                continue;
            }
            let key = perm.get(step).copied().ok_or(Error::DimensionMismatch)?;
            self.marks.set(key, val)?;
        }
        Ok(())
    }
}

/// Collects the nonzero entries of `rhs` as `(step, value)` seeds through `perm`.
fn permuted_seeds<K: Key>(
    rhs: &Scattered<K>,
    perm: &IndexVec<K, Position>,
    stage: &'static str,
) -> Result<Vec<(Position, f64)>, Error> {
    let mut seeds = Vec::with_capacity(rhs.touched_count());
    for &key in rhs.touched() {
        let val = rhs.get(key).unwrap_or(0.0);
        if val == 0.0 {
            continue;
        }
        if !val.is_finite() {
            return Err(Error::NumericalFailure { stage });
        }
        let step = perm.get(key).copied().ok_or(Error::DimensionMismatch)?;
        seeds.push((step, val));
    }
    Ok(seeds)
}

/// Applies `E_t ... E_1 L^-1 P` to `rhs`, returning the vector in permuted slot space.
pub(super) fn ftran_lower_and_etas(
    factor: &Factorization,
    rhs: &IndexVec<Row, f64>,
) -> Result<IndexVec<Position, f64>, Error> {
    if rhs.len() != factor.dim {
        return Err(Error::DimensionMismatch);
    }
    let mut work: IndexVec<Position, f64> = IndexVec::with_capacity(factor.dim);
    for (_, &orig_row) in factor.row_perm.iter() {
        let val = rhs.get(orig_row).copied().unwrap_or(0.0);
        if !val.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "ftran_input",
            });
        }
        let _ = work.push(val)?;
    }
    apply_lower_forward(factor, &mut work);
    for eta in &factor.etas {
        eta.apply_forward(&mut work);
    }
    Ok(work)
}

pub(super) fn ftran(
    factor: &Factorization,
    rhs: &IndexVec<Row, f64>,
) -> Result<IndexVec<Position, f64>, Error> {
    let mut work = ftran_lower_and_etas(factor, rhs)?;
    apply_upper_backward(factor, &mut work);
    unpermute_cols(factor, &work)
}

pub(super) fn btran(
    factor: &Factorization,
    rhs: &IndexVec<Position, f64>,
) -> Result<IndexVec<Row, f64>, Error> {
    if rhs.len() != factor.dim {
        return Err(Error::DimensionMismatch);
    }
    let mut work: IndexVec<Position, f64> = IndexVec::with_capacity(factor.dim);
    for (_, &orig_col) in factor.col_perm.iter() {
        let val = rhs.get(orig_col).copied().unwrap_or(0.0);
        if !val.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "btran_input",
            });
        }
        let _ = work.push(val)?;
    }
    apply_upper_transpose_forward(factor, &mut work);
    for eta in factor.etas.iter().rev() {
        eta.apply_transpose(&mut work);
    }
    apply_lower_transpose_backward(factor, &mut work, factor.dim);
    unpermute_rows(factor, &work)
}

/// Sparse FTRAN into `out`, using `work` as scratch.
///
/// Stale values in `work` are ignored, and every slot this solve writes is zeroed again.
pub(super) fn ftran_sparse(
    factor: &Factorization,
    rhs: &Scattered<Row>,
    out: &mut Scattered<Position>,
    work: &mut IndexVec<Position, f64>,
    zero_tol: f64,
) -> Result<(), Error> {
    if u32_to_usize(rhs.len()) != factor.dim
        || u32_to_usize(out.len()) != factor.dim
        || work.len() != factor.dim
    {
        return Err(Error::DimensionMismatch);
    }
    let result = ftran_reach(factor, rhs, Reach::new(out, work), zero_tol);
    if result.is_err() {
        out.clear();
        work.fill(factor.dim, 0.0);
    }
    result
}

fn ftran_reach(
    factor: &Factorization,
    rhs: &Scattered<Row>,
    mut reach: Reach<'_, Position>,
    zero_tol: f64,
) -> Result<(), Error> {
    let stage = "ftran_output";
    let seeds = permuted_seeds(rhs, &factor.inv_row_perm, "ftran_input")?;
    let mut search = Search::default();
    if !reach.search(&seeds, &factor.lower_cols, &mut search)? {
        reach.densify(&seeds)?;
        apply_lower_forward(factor, reach.work);
        for eta in &factor.etas {
            eta.apply_forward(reach.work);
        }
        apply_upper_backward(factor, reach.work);
        return reach.emit(factor.col_perm.keys(), &factor.col_perm, zero_tol, stage);
    }
    reach.eliminate(&search.order, &factor.lower_cols, None)?;
    for eta in &factor.etas {
        reach.eta_forward(eta)?;
    }

    let seeds = reach.nonzeros();
    if !reach.search(&seeds, &factor.upper_cols, &mut search)? {
        reach.densify(&seeds)?;
        apply_upper_backward(factor, reach.work);
        return reach.emit(factor.col_perm.keys(), &factor.col_perm, zero_tol, stage);
    }
    let diag_inv = Some(&factor.upper_diag_inv);
    reach.eliminate(&search.order, &factor.upper_cols, diag_inv)?;
    reach.emit(search.order.into_iter(), &factor.col_perm, zero_tol, stage)
}

/// Sparse BTRAN into `out`, using `work` as scratch.
///
/// Stale values in `work` are ignored, and every slot this solve writes is zeroed again.
pub(super) fn btran_sparse(
    factor: &Factorization,
    rhs: &Scattered<Position>,
    out: &mut Scattered<Row>,
    work: &mut IndexVec<Position, f64>,
    zero_tol: f64,
) -> Result<(), Error> {
    if u32_to_usize(rhs.len()) != factor.dim
        || u32_to_usize(out.len()) != factor.dim
        || work.len() != factor.dim
    {
        return Err(Error::DimensionMismatch);
    }
    let result = btran_reach(factor, rhs, Reach::new(out, work), zero_tol);
    if result.is_err() {
        out.clear();
        work.fill(factor.dim, 0.0);
    }
    result
}

fn btran_reach(
    factor: &Factorization,
    rhs: &Scattered<Position>,
    mut reach: Reach<'_, Row>,
    zero_tol: f64,
) -> Result<(), Error> {
    let stage = "btran_output";
    let seeds = permuted_seeds(rhs, &factor.inv_col_perm, "btran_input")?;
    let mut search = Search::default();
    if !reach.search(&seeds, &factor.upper_rows, &mut search)? {
        reach.densify(&seeds)?;
        apply_upper_transpose_forward(factor, reach.work);
        for eta in factor.etas.iter().rev() {
            eta.apply_transpose(reach.work);
        }
        apply_lower_transpose_backward(factor, reach.work, factor.dim);
        return reach.emit(factor.row_perm.keys(), &factor.row_perm, zero_tol, stage);
    }
    let diag_inv = Some(&factor.upper_diag_inv);
    reach.eliminate(&search.order, &factor.upper_rows, diag_inv)?;
    for eta in factor.etas.iter().rev() {
        reach.eta_transpose(eta)?;
    }

    if let Some(end) = reach.lower_transpose(&factor.lower_cols)? {
        let partial = reach.nonzeros();
        reach.densify(&partial)?;
        apply_lower_transpose_backward(factor, reach.work, end);
        return reach.emit(factor.row_perm.keys(), &factor.row_perm, zero_tol, stage);
    }
    let touched = reach.marks.touched().iter();
    let steps: Vec<Position> = touched.map(|key| Position::new(key.get())).collect();
    reach.emit(steps.into_iter(), &factor.row_perm, zero_tol, stage)
}

fn apply_lower_forward(factor: &Factorization, work: &mut IndexVec<Position, f64>) {
    for (step, col_entries) in factor.lower_cols.iter() {
        let w_k = work.get(step).copied().unwrap_or(0.0);
        if w_k == 0.0 {
            continue;
        }
        for &(i, l_ik) in col_entries {
            if let Some(slot_val) = work.get_mut(i) {
                *slot_val -= l_ik * w_k;
            }
        }
    }
}

fn apply_upper_backward(factor: &Factorization, work: &mut IndexVec<Position, f64>) {
    for &step in factor.order.iter().rev() {
        let raw = work.get(step).copied().unwrap_or(0.0);
        if raw == 0.0 {
            continue;
        }
        let diag_inv = factor.upper_diag_inv.get(step).copied().unwrap_or(0.0);
        let scaled = raw * diag_inv;
        if let Some(slot_val) = work.get_mut(step) {
            *slot_val = scaled;
        }
        if let Some(col_entries) = factor.upper_cols.get(step) {
            for &(i, u_ik) in col_entries {
                if let Some(slot_val) = work.get_mut(i) {
                    *slot_val -= u_ik * scaled;
                }
            }
        }
    }
}

fn apply_upper_transpose_forward(factor: &Factorization, work: &mut IndexVec<Position, f64>) {
    for &step in &factor.order {
        let raw = work.get(step).copied().unwrap_or(0.0);
        if raw == 0.0 {
            continue;
        }
        let diag_inv = factor.upper_diag_inv.get(step).copied().unwrap_or(0.0);
        let scaled = raw * diag_inv;
        if let Some(slot_val) = work.get_mut(step) {
            *slot_val = scaled;
        }
        if let Some(row_entries) = factor.upper_rows.get(step) {
            for &(j, u_kj) in row_entries {
                if let Some(slot_val) = work.get_mut(j) {
                    *slot_val -= u_kj * scaled;
                }
            }
        }
    }
}

/// Solves with `L^T` over the columns below `end`, given that columns `end..` are solved.
fn apply_lower_transpose_backward(
    factor: &Factorization,
    work: &mut IndexVec<Position, f64>,
    end: usize,
) {
    for idx in (0..end).rev() {
        let Ok(step) = slot::key_from_usize::<Position>("factor.steps", idx) else {
            break;
        };
        let Some(col_entries) = factor.lower_cols.get(step) else {
            continue;
        };
        if col_entries.is_empty() {
            continue;
        }
        let mut delta = 0.0_f64;
        for &(i, l_ik) in col_entries {
            let val = work.get(i).copied().unwrap_or(0.0);
            if val != 0.0 {
                delta += l_ik * val;
            }
        }
        if delta != 0.0
            && let Some(slot_val) = work.get_mut(step)
        {
            *slot_val -= delta;
        }
    }
}

fn unpermute_cols(
    factor: &Factorization,
    work: &IndexVec<Position, f64>,
) -> Result<IndexVec<Position, f64>, Error> {
    let mut out: IndexVec<Position, f64> = IndexVec::with_capacity(factor.dim);
    out.fill(factor.dim, 0.0);
    for (step, &orig_col) in factor.col_perm.iter() {
        let val = work.get(step).copied().unwrap_or(0.0);
        if !val.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "ftran_output",
            });
        }
        if let Some(slot_val) = out.get_mut(orig_col) {
            *slot_val = val;
        }
    }
    Ok(out)
}

fn unpermute_rows(
    factor: &Factorization,
    work: &IndexVec<Position, f64>,
) -> Result<IndexVec<Row, f64>, Error> {
    let mut out: IndexVec<Row, f64> = IndexVec::with_capacity(factor.dim);
    out.fill(factor.dim, 0.0);
    for (step, &orig_row) in factor.row_perm.iter() {
        let val = work.get(step).copied().unwrap_or(0.0);
        if !val.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "btran_output",
            });
        }
        if let Some(slot_val) = out.get_mut(orig_row) {
            *slot_val = val;
        }
    }
    Ok(out)
}
