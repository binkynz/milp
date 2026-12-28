//! Working-set selection and exact construction of the restricted model.

use milp_core::domain::{Endpoint, Interval};
use milp_core::index::IndexVec;

use super::SiftingEngine;
use super::pricing::{Candidate, Objective};
use crate::counter::StopKind;
use crate::error::Error;
use crate::model::Model;
use crate::slot::{Row, Var};
use crate::state::Status;

/// Smallest seed and pricing batch.
const MIN_BATCH: usize = 8;
/// Seed columns per row.
const SEED_PER_ROW: usize = 2;
/// Working-set size below which nothing is purged.
const MIN_PURGE_SIZE: usize = 64;
/// Working-set columns per row above which inactive columns are purged.
const PURGE_PER_ROW: usize = 4;
/// Reduced cost, relative to the column cost, up to which a column is worth keeping.
const KEEP_REDUCED_COST: f64 = 1e-3;

/// Result of building the restricted model.
#[derive(Debug)]
pub(super) enum Restriction {
    /// The restricted model over `columns`.
    Ready(Box<Model>),
    /// A shifted row bound or the objective offset does not fit the model range.
    Overflow,
    /// A cooperative limit fired during the build.
    Stopped(StopKind),
}

impl SiftingEngine<'_, '_> {
    /// Returns the size of the first working set.
    pub(super) fn seed_target(model: &Model) -> usize {
        model
            .row_count()
            .saturating_mul(SEED_PER_ROW)
            .max(MIN_BATCH)
    }

    /// Returns the largest number of columns one pricing pass may add.
    pub(super) fn batch_limit(&self) -> usize {
        self.model.row_count().max(MIN_BATCH)
    }

    /// Returns the working-set size above which inactive columns are purged.
    fn purge_limit(&self) -> usize {
        self.model
            .row_count()
            .saturating_mul(PURGE_PER_ROW)
            .max(MIN_PURGE_SIZE)
    }

    /// Fills the working set with the starting basis, free columns, and then the columns
    /// whose cost gains most by leaving their resting bound.
    pub(super) fn seed(&mut self) -> Result<(), Error> {
        let mut ranked = Vec::with_capacity(self.model.var_count());
        for (var, &status) in self.resting.iter() {
            let cost = Self::entry(self.core.state().costs(), var)?;
            let basic = self.warm.as_ref().is_some_and(|warm| warm.is_basic(var));
            let score = match status {
                _ if basic => f64::INFINITY,
                Status::SuperBasic => f64::MAX,
                Status::AtLower => -cost,
                Status::AtUpper => cost,
                Status::Fixed | Status::Basic { .. } => f64::NEG_INFINITY,
            };
            ranked.push(Candidate { var, score });
        }
        Candidate::rank(&mut ranked);
        for cand in ranked.iter().take(Self::seed_target(self.model)) {
            let _ = self.active.insert(cand.var);
        }
        self.columns = self.active.iter().collect();
        self.pending_ops = self.pending_ops.saturating_add(ranked.len());
        Ok(())
    }

    /// Moves every priced column into the working set.
    pub(super) fn add_vars(&mut self) {
        self.recent.clear();
        for cand in self.priced.drain(..) {
            let _ = self.active.insert(cand.var);
            let _ = self.recent.insert(cand.var);
        }
        self.columns = self.active.iter().collect();
    }

    /// Shrinks an oversized working set to half its limit, dropping columns of largest
    /// reduced cost first.
    ///
    /// Basic columns, columns added last round, columns of small reduced cost, and columns
    /// purged before all stay. Requires optimal duals in `multipliers`.
    pub(super) fn purge(&mut self) -> Result<(), Error> {
        let size = self.columns.len().saturating_add(self.priced.len());
        let limit = self.purge_limit();
        if size <= limit {
            return Ok(());
        }
        let mut idle = Vec::new();
        let mut ops = 0_usize;
        for &var in self.columns.as_slice() {
            let basic = self.warm.as_ref().is_some_and(|warm| warm.is_basic(var));
            if basic || self.recent.contains(var) || self.purged.contains(var) {
                continue;
            }
            let (rc, _) = self.reduced_cost(var, Objective::Cost)?;
            let cost = Self::entry(self.core.state().costs(), var)?;
            let score = rc.abs();
            if score > KEEP_REDUCED_COST * (1.0 + cost.abs()) {
                idle.push(Candidate { var, score });
            }
            ops = ops.saturating_add(self.col_ops(var));
        }
        // The next restriction polls again, so a stop waits for it.
        let _ = self.tick(ops);
        Candidate::rank(&mut idle);
        for cand in idle.iter().take(size.saturating_sub(limit / 2)) {
            let _ = self.active.remove(cand.var);
            let _ = self.purged.insert(cand.var);
        }
        self.columns = self.active.iter().collect();
        Ok(())
    }

    /// Builds the model over the working set with pinned columns folded in exactly.
    pub(super) fn restrict(&mut self) -> Result<Restriction, Error> {
        let mut shifts: IndexVec<Row, i128> = IndexVec::with_capacity(self.model.row_count());
        shifts.fill(self.model.row_count(), 0);
        let mut offset = i128::from(self.model.obj_offset());
        for var in self.model.bounds().keys() {
            if self.active.contains(var) {
                continue;
            }
            let pin = i128::from(self.pinned_value(var)?);
            let ops = if pin == 0 { 1 } else { self.col_ops(var) };
            if let Some(stop) = self.tick(ops) {
                return Ok(Restriction::Stopped(stop));
            }
            if pin == 0 {
                continue;
            }
            let cost = self.model.obj_coeff(var).ok_or(Error::DimensionMismatch)?;
            // One product of two `i64` values always fits; only the sums can overflow.
            let Some(total) = offset.checked_add(i128::from(cost) * pin) else {
                return Ok(Restriction::Overflow);
            };
            offset = total;
            let (rows, coeffs) = self.model.col(var).ok_or(Error::DimensionMismatch)?;
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                let shift = shifts.get_mut(row).ok_or(Error::DimensionMismatch)?;
                let Some(total) = shift.checked_add(i128::from(coeff) * pin) else {
                    return Ok(Restriction::Overflow);
                };
                *shift = total;
            }
        }

        let mut builder = Model::builder().with_sense(self.model.sense());
        let Some(offset) = Self::model_range(offset) else {
            return Ok(Restriction::Overflow);
        };
        builder.set_obj_offset(offset)?;
        for (row, interval) in self.core.state().row_bounds().iter() {
            let shift = Self::entry(&shifts, row)?;
            let Some(interval) = Self::shifted(interval, shift) else {
                return Ok(Restriction::Overflow);
            };
            let _ = builder.add_row(interval)?;
        }
        let mut entries: Vec<(Row, i64)> = Vec::new();
        // A copy, since polling for a stop borrows the engine.
        let columns = self.columns.clone();
        for &var in columns.as_slice() {
            let bounds = Self::entry(self.core.state().bounds(), var)?;
            let cost = self.model.obj_coeff(var).ok_or(Error::DimensionMismatch)?;
            let (rows, coeffs) = self.model.col(var).ok_or(Error::DimensionMismatch)?;
            entries.clear();
            entries.extend(rows.iter().copied().zip(coeffs.iter().copied()));
            let _ = builder.add_col_with_entries(bounds, cost, &entries)?;
            if let Some(stop) = self.tick(self.col_ops(var)) {
                return Ok(Restriction::Stopped(stop));
            }
        }
        if let Some(stop) = self.flush_ops() {
            return Ok(Restriction::Stopped(stop));
        }
        Ok(Restriction::Ready(Box::new(builder.build()?)))
    }

    /// Returns the exact value a pinned column rests at.
    fn pinned_value(&self, var: Var) -> Result<i64, Error> {
        let interval = Self::entry(self.core.state().bounds(), var)?;
        let endpoint = match Self::entry(&self.resting, var)? {
            Status::AtLower | Status::Fixed => *interval.lower(),
            Status::AtUpper => *interval.upper(),
            Status::SuperBasic => Endpoint::Finite(0),
            Status::Basic { .. } => return Err(Error::DimensionMismatch),
        };
        endpoint.finite().ok_or(Error::InvalidBound)
    }

    /// Returns `interval - shift`, or `None` when a finite endpoint leaves the model range.
    fn shifted(interval: &Interval<i64>, shift: i128) -> Option<Interval<i64>> {
        let translate = |endpoint: &Endpoint<i64>| match endpoint {
            Endpoint::Unbounded => Some(Endpoint::Unbounded),
            Endpoint::Finite(value) => i128::from(*value)
                .checked_sub(shift)
                .and_then(Self::model_range)
                .map(Endpoint::Finite),
        };
        Interval::new(translate(interval.lower())?, translate(interval.upper())?).ok()
    }

    /// Narrows `value` to the range a model accepts, which excludes `i64::MIN`.
    fn model_range(value: i128) -> Option<i64> {
        i64::try_from(value).ok().filter(|&v| v != i64::MIN)
    }
}
