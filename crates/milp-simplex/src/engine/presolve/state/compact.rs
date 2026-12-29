//! Compaction of active [`PresolveState`] arrays into a reduced immutable [`Model`] and
//! matching [`Postsolve`] stack.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::coord::{OrigCol, OrigRow, PresolvedCol, PresolvedRow, SpaceMap};
use milp_core::index::{CapacityError, IndexVec, Key, TableKind};
use milp_core::util::usize_to_u64;

use super::{PresolveState, orient_cost};
use crate::engine::lp::Model;
use crate::engine::presolve::activity::wide_to_coeff;
use crate::engine::presolve::basis_map::BasisMap;
use crate::engine::presolve::postsolve::Postsolve;
use crate::engine::types::{Error, LpCol, LpRow, RunControl};

impl PresolveState {
    pub(in crate::engine::presolve) fn into_reduced_model(
        self,
        control: &mut RunControl<'_>,
    ) -> Result<(Model, Postsolve), Error> {
        let ops = usize_to_u64(
            self.active_col_count
                .saturating_add(self.active_row_count)
                .saturating_add(self.active_nnz),
        )
        .max(1);
        control.charge_ops_or_stop(CounterFamily::Scan, Ops::new(ops))?;

        let mut orig_to_red_col: IndexVec<OrigCol, Option<PresolvedCol>> =
            IndexVec::try_constant(self.orig_var_count, None)?;
        let mut red_to_orig_col: IndexVec<PresolvedCol, OrigCol> =
            IndexVec::with_capacity(self.active_col_count);
        let mut builder = Model::builder().with_sense(self.sense);
        let offset = wide_to_coeff(self.obj_offset).ok_or(Error::ExactOverflow)?;
        builder.set_obj_offset_coeff(orient_cost(self.sense, offset));
        for idx in 0..self.orig_var_count {
            let raw = u32::try_from(idx)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Columns, idx))?;
            let orig = LpCol::new(raw);
            if !self.active_cols.contains(orig) {
                continue;
            }
            let bounds = *self.var_bounds.get(orig).ok_or(Error::DimensionMismatch)?;
            let min_c = *self.min_obj.get(orig).ok_or(Error::DimensionMismatch)?;
            let red = builder.add_var_coeff(bounds, orient_cost(self.sense, min_c))?;
            *orig_to_red_col
                .get_mut(OrigCol::from_index(raw))
                .ok_or(Error::DimensionMismatch)? = Some(PresolvedCol::from_index(red.get()));
            let _ = red_to_orig_col.push(OrigCol::from_index(raw))?;
        }
        let mut orig_to_red_row: IndexVec<OrigRow, Option<PresolvedRow>> =
            IndexVec::try_constant(self.orig_row_count, None)?;
        let mut red_to_orig_row: IndexVec<PresolvedRow, OrigRow> =
            IndexVec::with_capacity(self.active_row_count);
        let mut entries = Vec::new();
        for idx in 0..self.orig_row_count {
            let raw = u32::try_from(idx)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, idx))?;
            let orig = LpRow::new(raw);
            if !self.active_rows.contains(orig) {
                continue;
            }
            let bounds = *self.row_bounds.get(orig).ok_or(Error::DimensionMismatch)?;
            let row_raw = self.by_row.get(orig).ok_or(Error::DimensionMismatch)?;
            entries.clear();
            entries.reserve(row_raw.len());
            for e in row_raw {
                let red_c = orig_to_red_col
                    .get(OrigCol::from_index(e.col.get()))
                    .copied()
                    .flatten()
                    .ok_or(Error::DimensionMismatch)?;
                entries.push((LpCol::from_index(red_c.get()), e.coeff));
            }
            entries.sort_unstable_by_key(|&(c, _)| c);
            let red = builder.add_row_entries_coeff(bounds, &entries)?;
            *orig_to_red_row
                .get_mut(OrigRow::from_index(raw))
                .ok_or(Error::DimensionMismatch)? = Some(PresolvedRow::from_index(red.get()));
            let _ = red_to_orig_row.push(OrigRow::from_index(raw))?;
        }
        let model = builder.build()?;
        let map = BasisMap::new(
            self.orig_var_count,
            self.orig_row_count,
            SpaceMap::from_entries(orig_to_red_col),
            red_to_orig_col,
            SpaceMap::from_entries(orig_to_red_row),
            red_to_orig_row,
        )?;
        Ok((model, Postsolve::new(map, self.ops)))
    }
}
