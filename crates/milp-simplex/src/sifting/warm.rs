//! Basis snapshots carried between restricted models and into the full one.

use milp_core::domain::Interval;
use milp_core::index::{BitSet, IndexVec};

use crate::basis::SimplexCore;
use crate::counter::RunControl;
use crate::error::Error;
use crate::model::Model;
use crate::slot::{self, Position, Row, Var};
use crate::state::{self, Partition, Status};

/// Basis in full column space, independent of any restricted column numbering.
#[derive(Clone, Debug)]
pub(super) struct WarmBasis {
    /// Basic structural columns of the full model.
    structurals: BitSet<Var>,
    /// Nonbasic status of each row logical, or `None` when it is basic.
    logicals: IndexVec<Row, Option<Status>>,
}

impl WarmBasis {
    /// Records the basis of `core`, whose column `j` is column `columns[j]` out of
    /// `var_count` in the full model, and updates the `resting` status of those columns.
    pub(super) fn capture(
        core: &SimplexCore,
        columns: &IndexVec<Var, Var>,
        var_count: u32,
        resting: &mut IndexVec<Var, Status>,
    ) -> Result<WarmBasis, Error> {
        let state = core.state();
        let mut structurals = BitSet::new(var_count);
        for (sub_var, &var) in columns.iter() {
            let col = state::structural_col(sub_var);
            let status = state
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            if status.is_basic() {
                let _ = structurals.insert(var);
            }
            *resting.get_mut(var).ok_or(Error::DimensionMismatch)? =
                Self::resting_status(status, state.col_bounds(col)?);
        }
        let mut logicals = IndexVec::with_capacity(state.row_count());
        for (row, &interval) in state.row_bounds().iter() {
            let col = state::logical_col(state.var_count(), row)?;
            let status = state
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            let _: Row = logicals.push(
                status
                    .is_nonbasic()
                    .then(|| Self::resting_status(status, interval)),
            )?;
        }
        Ok(WarmBasis {
            structurals,
            logicals,
        })
    }

    /// Returns `status` where `interval` supports it and the canonical status otherwise.
    const fn resting_status(status: Status, interval: Interval<i64>) -> Status {
        match (Status::default_nonbasic(interval).0, status) {
            (Status::AtLower, Status::AtUpper) if interval.upper().is_finite() => Status::AtUpper,
            (canonical, _) => canonical,
        }
    }

    /// Returns `true` when structural column `var` is basic.
    pub(super) fn is_basic(&self, var: Var) -> bool {
        self.structurals.contains(var)
    }

    /// Returns the number of basic structural columns.
    pub(super) fn structural_count(&self) -> u32 {
        self.structurals.count_ones()
    }

    /// Expresses this basis over `columns`, which must include every basic structural.
    ///
    /// A basic logical keeps the slot of its own row and each basic structural takes the
    /// slot of a nonbasic logical, so no slot is ever claimed twice.
    pub(super) fn partition(
        &self,
        resting: &IndexVec<Var, Status>,
        columns: &IndexVec<Var, Var>,
        bounds: &IndexVec<Var, Interval<i64>>,
    ) -> Result<Partition, Error> {
        let mut partition = Partition::new_logical(bounds, self.logicals.len())?;
        let mut open = self
            .logicals
            .iter()
            .filter_map(|(row, status)| status.map(|status| (row, status)));
        for (sub_var, &var) in columns.iter() {
            let col = state::structural_col(sub_var);
            if self.is_basic(var) {
                let (row, status) = open.next().ok_or(Error::DimensionMismatch)?;
                let _ = partition.pivot(Position::new(row.get()), col, status)?;
            } else {
                let status = resting.get(var).copied().ok_or(Error::DimensionMismatch)?;
                partition.set_nonbasic_status(col, status)?;
            }
        }
        if open.next().is_some() {
            return Err(Error::DimensionMismatch);
        }
        Ok(partition)
    }

    /// Replaces the basis of `core` with `partition` and factorizes it.
    pub(super) fn install(
        partition: Partition,
        model: &Model,
        core: &mut SimplexCore,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let row_count = slot::checked_len("sifting.rows", model.row_count())?;
        core.invalidate_factor();
        *core.state_mut().partition_mut() = partition;
        core.weights_mut().reset(row_count);
        let scaling = core.scaling().clone();
        core.state_mut().sync_all_nonbasic_primals(&scaling)?;
        core.refactorize(model, control)
    }
}
