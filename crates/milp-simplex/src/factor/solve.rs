//! Hyper-sparse FTRAN (`B x = b`) and BTRAN (`B^T y = c`) triangular solves.
//!
//! Every triangular stage follows Gilbert and Peierls: an iterative depth-first search
//! finds the steps the solve can reach from its nonzeros, and arithmetic then runs over
//! those steps in topological order. The search walks columns of `L` and `U` for FTRAN,
//! and rows of `U` and `L` for BTRAN, so no stage scans all `dim` steps.
//!
//! Each search finishes before its stage does any arithmetic. When the reach exceeds
//! `dim / DENSE_REACH_DIVISOR`, dense sweeps therefore resume from the start of that
//! stage, keeping the results of the completed ones and applying nothing twice.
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

/// Buffers of the depth-first search, reused across the stages of one solve.
#[derive(Default)]
struct Search<'e> {
    /// Nonzero right-hand side entries of the current stage.
    seeds: Vec<(Position, f64)>,
    /// Reached steps, in topological order once a search completes.
    order: Vec<Position>,
    /// Open steps with their unvisited children.
    stack: Vec<(Position, std::slice::Iter<'e, (Position, f64)>)>,
}

impl Search<'_> {
    /// Loads the nonzero entries of `rhs` as seeds, mapping keys to steps through `perm`.
    fn load<K: Key>(
        &mut self,
        rhs: &Scattered<K>,
        perm: &IndexVec<K, Position>,
        stage: &'static str,
    ) -> Result<(), Error> {
        self.seeds.clear();
        for &key in rhs.touched() {
            let val = rhs.get(key).ok_or(Error::DimensionMismatch)?;
            if val == 0.0 {
                continue;
            }
            if !val.is_finite() {
                return Err(Error::NumericalFailure { stage });
            }
            let step = perm.get(key).copied().ok_or(Error::DimensionMismatch)?;
            self.seeds.push((step, val));
        }
        Ok(())
    }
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

    /// Marks `step` with value zero, returning `false` if it was already marked.
    fn enter(&mut self, step: Position) -> Result<bool, Error> {
        let key = K::from_index(step.get());
        if self.marks.is_marked(key) {
            return Ok(false);
        }
        self.marks.set(key, 0.0)?;
        *self.work.get_mut(step).ok_or(Error::DimensionMismatch)? = 0.0;
        Ok(true)
    }

    /// Returns the value at `step`, which is zero unless marked.
    fn value(&self, step: Position) -> Result<f64, Error> {
        if self.marks.is_marked(K::from_index(step.get())) {
            self.work.get(step).copied().ok_or(Error::DimensionMismatch)
        } else {
            Ok(0.0)
        }
    }

    /// Marks every step reachable from the seeds along `edges` and loads the seed values.
    ///
    /// Leaves the reach in `search.order`, or returns `false` once it exceeds the density
    /// limit. The seeds must include every marked step holding a nonzero value.
    fn search<'e>(&mut self, edges: &'e Edges, search: &mut Search<'e>) -> Result<bool, Error> {
        let Search {
            seeds,
            order,
            stack,
        } = search;
        order.clear();
        stack.clear();
        self.marks.clear();
        if seeds.len() > self.limit {
            return Ok(false);
        }
        for &(seed, _) in &*seeds {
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
                    if self.marks.touched_count() > self.limit {
                        return Ok(false);
                    }
                    let next = edges.get(child).ok_or(Error::DimensionMismatch)?;
                    stack.push((child, next.iter()));
                }
            }
        }
        order.reverse();
        for &(seed, val) in &*seeds {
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
        let mut delta = 0.0_f64;
        for &(source, mult) in eta.entries() {
            let val = self.value(source)?;
            if val != 0.0 {
                delta += mult * val;
            }
        }
        self.subtract(eta.target(), delta)
    }

    /// Applies `E^T * w`, extending the reach to the eta sources when they fill in.
    fn eta_transpose(&mut self, eta: &RowEta) -> Result<(), Error> {
        let val = self.value(eta.target())?;
        if val == 0.0 {
            return Ok(());
        }
        for &(source, mult) in eta.entries() {
            self.subtract(source, mult * val)?;
        }
        Ok(())
    }

    fn subtract(&mut self, step: Position, delta: f64) -> Result<(), Error> {
        if delta != 0.0 {
            let _ = self.enter(step)?;
            *self.work.get_mut(step).ok_or(Error::DimensionMismatch)? -= delta;
        }
        Ok(())
    }

    /// Replaces the seeds of `search` with the marked steps holding nonzero values.
    fn reseed(&self, search: &mut Search<'_>) -> Result<(), Error> {
        search.seeds.clear();
        for key in self.marks.touched() {
            let step = Position::new(key.get());
            let val = *self.work.get(step).ok_or(Error::DimensionMismatch)?;
            if val != 0.0 {
                search.seeds.push((step, val));
            }
        }
        Ok(())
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

impl Reach<'_, Position> {
    /// Solves `B x = rhs`, leaving `x` in the output buffer.
    fn ftran(
        mut self,
        factor: &Factorization,
        rhs: &Scattered<Row>,
        zero_tol: f64,
    ) -> Result<(), Error> {
        let stage = "ftran_output";
        let mut search = Search::default();
        search.load(rhs, &factor.inv_row_perm, "ftran_input")?;
        if !self.search(&factor.lower_cols, &mut search)? {
            self.densify(&search.seeds)?;
            factor.sweep_lower(self.work)?;
            for eta in &factor.etas {
                eta.apply_forward(self.work);
            }
            factor.sweep_upper(self.work)?;
            return self.emit(factor.col_perm.keys(), &factor.col_perm, zero_tol, stage);
        }
        self.eliminate(&search.order, &factor.lower_cols, None)?;
        for eta in &factor.etas {
            self.eta_forward(eta)?;
        }

        self.reseed(&mut search)?;
        if !self.search(&factor.upper_cols, &mut search)? {
            self.densify(&search.seeds)?;
            factor.sweep_upper(self.work)?;
            return self.emit(factor.col_perm.keys(), &factor.col_perm, zero_tol, stage);
        }
        let diag_inv = Some(&factor.upper_diag_inv);
        self.eliminate(&search.order, &factor.upper_cols, diag_inv)?;
        self.emit(search.order.into_iter(), &factor.col_perm, zero_tol, stage)
    }
}

impl Reach<'_, Row> {
    /// Solves `B^T y = rhs`, leaving `y` in the output buffer.
    fn btran(
        mut self,
        factor: &Factorization,
        rhs: &Scattered<Position>,
        zero_tol: f64,
    ) -> Result<(), Error> {
        let stage = "btran_output";
        let mut search = Search::default();
        search.load(rhs, &factor.inv_col_perm, "btran_input")?;
        if !self.search(&factor.upper_rows, &mut search)? {
            self.densify(&search.seeds)?;
            factor.sweep_upper_transpose(self.work)?;
            for eta in factor.etas.iter().rev() {
                eta.apply_transpose(self.work);
            }
            factor.sweep_lower_transpose(self.work)?;
            return self.emit(factor.row_perm.keys(), &factor.row_perm, zero_tol, stage);
        }
        let diag_inv = Some(&factor.upper_diag_inv);
        self.eliminate(&search.order, &factor.upper_rows, diag_inv)?;
        for eta in factor.etas.iter().rev() {
            self.eta_transpose(eta)?;
        }

        self.reseed(&mut search)?;
        if !self.search(factor.lower_rows(), &mut search)? {
            self.densify(&search.seeds)?;
            factor.sweep_lower_transpose(self.work)?;
            return self.emit(factor.row_perm.keys(), &factor.row_perm, zero_tol, stage);
        }
        self.eliminate(&search.order, factor.lower_rows(), None)?;
        self.emit(search.order.into_iter(), &factor.row_perm, zero_tol, stage)
    }
}

/// Dense triangular sweeps and permutations.
impl Factorization {
    /// Returns `rhs` permuted into step order.
    fn permute<K: Key>(
        rhs: &IndexVec<K, f64>,
        perm: &IndexVec<Position, K>,
        stage: &'static str,
    ) -> Result<IndexVec<Position, f64>, Error> {
        if rhs.len() != perm.len() {
            return Err(Error::DimensionMismatch);
        }
        let mut work: IndexVec<Position, f64> = IndexVec::with_capacity(perm.len());
        for (_, &key) in perm.iter() {
            let val = *rhs.get(key).ok_or(Error::DimensionMismatch)?;
            if !val.is_finite() {
                return Err(Error::NumericalFailure { stage });
            }
            let _ = work.push(val)?;
        }
        Ok(work)
    }

    /// Returns the solution in `work` permuted out of step order.
    fn unpermute<K: Key>(
        work: &IndexVec<Position, f64>,
        perm: &IndexVec<Position, K>,
        stage: &'static str,
    ) -> Result<IndexVec<K, f64>, Error> {
        let mut out: IndexVec<K, f64> = IndexVec::with_capacity(perm.len());
        out.fill(perm.len(), 0.0);
        for (step, &key) in perm.iter() {
            let val = *work.get(step).ok_or(Error::DimensionMismatch)?;
            if !val.is_finite() {
                return Err(Error::NumericalFailure { stage });
            }
            *out.get_mut(key).ok_or(Error::DimensionMismatch)? = val;
        }
        Ok(out)
    }

    /// Solves with `L`.
    fn sweep_lower(&self, work: &mut IndexVec<Position, f64>) -> Result<(), Error> {
        for (step, entries) in self.lower_cols.iter() {
            let val = *work.get(step).ok_or(Error::DimensionMismatch)?;
            if val == 0.0 {
                continue;
            }
            for &(row, mult) in entries {
                *work.get_mut(row).ok_or(Error::DimensionMismatch)? -= mult * val;
            }
        }
        Ok(())
    }

    /// Solves with `U`.
    fn sweep_upper(&self, work: &mut IndexVec<Position, f64>) -> Result<(), Error> {
        for &step in self.order.iter().rev() {
            self.sweep_pivot(step, &self.upper_cols, work)?;
        }
        Ok(())
    }

    /// Solves with `U^T`.
    fn sweep_upper_transpose(&self, work: &mut IndexVec<Position, f64>) -> Result<(), Error> {
        for &step in &self.order {
            self.sweep_pivot(step, &self.upper_rows, work)?;
        }
        Ok(())
    }

    /// Scales `step` by its reciprocal diagonal of `U` and eliminates it along `edges`.
    fn sweep_pivot(
        &self,
        step: Position,
        edges: &Edges,
        work: &mut IndexVec<Position, f64>,
    ) -> Result<(), Error> {
        let slot_val = work.get_mut(step).ok_or(Error::DimensionMismatch)?;
        if *slot_val == 0.0 {
            return Ok(());
        }
        *slot_val *= self
            .upper_diag_inv
            .get(step)
            .ok_or(Error::DimensionMismatch)?;
        let val = *slot_val;
        for &(other, mult) in edges.get(step).ok_or(Error::DimensionMismatch)? {
            *work.get_mut(other).ok_or(Error::DimensionMismatch)? -= mult * val;
        }
        Ok(())
    }

    /// Solves with `L^T`.
    fn sweep_lower_transpose(&self, work: &mut IndexVec<Position, f64>) -> Result<(), Error> {
        for (idx, entries) in self.lower_cols.as_slice().iter().enumerate().rev() {
            let mut delta = 0.0_f64;
            for &(row, mult) in entries {
                let val = *work.get(row).ok_or(Error::DimensionMismatch)?;
                if val != 0.0 {
                    delta += mult * val;
                }
            }
            if delta != 0.0 {
                let step = slot::key_from_usize::<Position>("factor.steps", idx)?;
                *work.get_mut(step).ok_or(Error::DimensionMismatch)? -= delta;
            }
        }
        Ok(())
    }
}

/// Applies `E_t ... E_1 L^-1 P` to `rhs`, returning the vector in permuted slot space.
pub(super) fn ftran_lower_and_etas(
    factor: &Factorization,
    rhs: &IndexVec<Row, f64>,
) -> Result<IndexVec<Position, f64>, Error> {
    let mut work = Factorization::permute(rhs, &factor.row_perm, "ftran_input")?;
    factor.sweep_lower(&mut work)?;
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
    factor.sweep_upper(&mut work)?;
    Factorization::unpermute(&work, &factor.col_perm, "ftran_output")
}

pub(super) fn btran(
    factor: &Factorization,
    rhs: &IndexVec<Position, f64>,
) -> Result<IndexVec<Row, f64>, Error> {
    let mut work = Factorization::permute(rhs, &factor.col_perm, "btran_input")?;
    factor.sweep_upper_transpose(&mut work)?;
    for eta in factor.etas.iter().rev() {
        eta.apply_transpose(&mut work);
    }
    factor.sweep_lower_transpose(&mut work)?;
    Factorization::unpermute(&work, &factor.row_perm, "btran_output")
}

/// Sparse FTRAN into `out`, using `work` as scratch.
///
/// Stale values in `work` are ignored. Every slot this solve writes is zeroed again, and
/// an error leaves both buffers entirely clear.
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
    let result = Reach::new(out, work).ftran(factor, rhs, zero_tol);
    if result.is_err() {
        out.clear();
        work.fill(factor.dim, 0.0);
    }
    result
}

/// Sparse BTRAN into `out`, using `work` as scratch.
///
/// Stale values in `work` are ignored. Every slot this solve writes is zeroed again, and
/// an error leaves both buffers entirely clear.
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
    let result = Reach::new(out, work).btran(factor, rhs, zero_tol);
    if result.is_err() {
        out.clear();
        work.fill(factor.dim, 0.0);
    }
    result
}
