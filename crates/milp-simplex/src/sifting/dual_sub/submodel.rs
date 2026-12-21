//! Working-set submodel assembly and dual solution translation for [`DualSub`].

use std::sync::Arc;

use milp_core::clock;

use super::DualSub;
use crate::index::Key as _;
use crate::model::{self, builder, column, row, term};
use crate::session::{self, snapshot};
use crate::sifting::working_set;
use crate::{scale, slot, state};

impl DualSub {
    pub(super) fn assemble_submodel(
        &mut self,
        model: &model::Model,
        state: &state::State,
        working_set: &working_set::WorkingSet,
        ops: &mut u64,
    ) -> Result<Option<Box<session::Session>>, session::InvariantError> {
        let missing = session::InvariantError {
            at: "dual_sub::rebuild_submodel",
        };
        let active = working_set.active_structurals();
        let sub_cols = active.len();
        let rows = model.rows() as usize;
        self.active_col_map.clear();
        self.active_col_map.extend_from_slice(active);

        let mut builder = builder::Builder::new();
        let mut col_ids = Vec::with_capacity(sub_cols);
        let mut row_entries: Vec<Vec<(column::Id, term::Coefficient)>> = vec![Vec::new(); rows];
        let mut obj_terms: Vec<(column::Id, term::Coefficient)> = Vec::new();
        let mut sub_statuses = Vec::with_capacity(sub_cols.saturating_add(rows));
        *ops = u64::try_from(sub_cols.saturating_add(rows)).unwrap_or(u64::MAX);

        let by_col = model.by_column();
        for &var in active {
            let bounds = state.domain().bounds(var)?;
            let Ok(cid) = builder.column(bounds) else {
                return Ok(None);
            };
            col_ids.push(cid);

            let p_status = self
                .parent_statuses
                .get(var.slot())
                .copied()
                .unwrap_or(snapshot::Status::Lower);
            sub_statuses.push(p_status);

            let cost = self.obj_int.get(var.slot()).copied().unwrap_or(0);
            if cost != 0 {
                let Ok(coeff) = term::Coefficient::new(cost) else {
                    return Ok(None);
                };
                obj_terms.push((cid, coeff));
            }

            let col_u32 = u32::try_from(var.slot()).map_err(|_| missing)?;
            let (col_rows, col_vals) = by_col.line_slices(col_u32).ok_or(missing)?;
            *ops = ops.saturating_add(col_rows.len() as u64);
            for (&row, &val) in col_rows.iter().zip(col_vals) {
                let Ok(coeff) = term::Coefficient::new(val) else {
                    return Ok(None);
                };
                if let Some(target_row) = row_entries.get_mut(row.slot()) {
                    target_row.push((cid, coeff));
                }
            }
        }

        let parent_cols = model.columns() as usize;
        for (r_idx, entries) in row_entries.into_iter().enumerate() {
            let row_slot = slot::Row::from_slot(u32::try_from(r_idx).map_err(|_| missing)?);
            let range = *model.ranges().get(row_slot).ok_or(missing)?;
            let fixed_act = self.fixed_activity.get(r_idx).copied().unwrap_or(0);
            let Some(shifted_range) = shift_range(range, fixed_act) else {
                return Ok(None);
            };
            let Ok(terms) = term::Terms::new(entries) else {
                return Ok(None);
            };
            if builder.row(terms, shifted_range).is_err() {
                return Ok(None);
            }
            let log_status = self
                .parent_statuses
                .get(parent_cols.saturating_add(r_idx))
                .copied()
                .unwrap_or(snapshot::Status::Basic);
            sub_statuses.push(log_status);
        }

        let Ok(sub_obj) = term::Terms::new(obj_terms) else {
            return Ok(None);
        };
        let Ok((ready, _)) = builder.objective(sub_obj) else {
            return Ok(None);
        };
        let sub_model = Arc::new(ready.build());
        let snap =
            snapshot::Snapshot::from_statuses(&sub_model, &sub_statuses).map_err(|_| missing)?;
        let mut sess = session::Session::new(Arc::clone(&sub_model), self.policy);
        if sub_cols > 0 && sess.load(&snap).is_err() {
            return Ok(None);
        }
        Ok(Some(Box::new(sess)))
    }

    pub(super) fn capture_sub_solution(
        &mut self,
        parent_model: &model::Model,
        parent_scaling: &scale::Scaling,
        parent_state: &mut state::State,
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "dual_sub::capture_sub_solution",
        };
        let Some(ref sess) = self.sub_session else {
            return Err(missing);
        };
        let sub_state = sess.state();
        let sub_scaling = sess.scaling();
        let sub_part = sub_state.partition();
        let rows = parent_model.rows() as usize;
        let sub_cols = self.active_col_map.len();
        let parent_cols = parent_model.columns() as usize;
        let mut ops =
            u64::try_from(sub_cols.saturating_add(rows.saturating_mul(2))).unwrap_or(u64::MAX);

        for (sub_idx, &p_var) in self.active_col_map.iter().enumerate() {
            let sub_var = slot::Var::from_slot(u32::try_from(sub_idx).map_err(|_| missing)?);
            let status = snapshot::Status::from(sub_part.status(sub_var)?);
            if let Some(dst) = self.parent_statuses.get_mut(p_var.slot()) {
                *dst = status;
            }
        }
        for r in 0..rows {
            let sub_log = slot::Var::from_slot(
                u32::try_from(sub_cols.saturating_add(r)).map_err(|_| missing)?,
            );
            let status = snapshot::Status::from(sub_part.status(sub_log)?);
            if let Some(dst) = self.parent_statuses.get_mut(parent_cols.saturating_add(r)) {
                *dst = status;
            }
        }

        let sub_y = sub_state.price().y().values();
        let mut parent_y = vec![0.0_f64; rows];
        let sub_cost_exp = sub_state.costs().exponent();
        let par_cost_exp = parent_state.costs().exponent();
        for (r, dst) in parent_y.iter_mut().enumerate() {
            let row = slot::Row::from_slot(u32::try_from(r).map_err(|_| missing)?);
            let y_sub_r = *sub_y.get(r).ok_or(missing)?;
            let sub_row_exp = sub_scaling.exponent(row).unwrap_or(0);
            let par_row_exp = parent_scaling.exponent(row).unwrap_or(0);
            let exp_diff = (sub_cost_exp - sub_row_exp) - (par_cost_exp - par_row_exp);
            *dst = y_sub_r * scale::Scaling::power(exp_diff);
        }
        parent_state.copy_duals_from_slice(&parent_y)?;

        let by_col = parent_scaling.by_column();
        for &p_var in &self.active_col_map {
            let col = u32::try_from(p_var.slot()).map_err(|_| missing)?;
            let (col_rows, col_vals) = by_col.line_slices(col).ok_or(missing)?;
            ops = ops.saturating_add(col_rows.len() as u64 + 1);
            let mut dot = 0.0_f64;
            for (&row, &val) in col_rows.iter().zip(col_vals) {
                let y = *parent_y.get(row.slot()).ok_or(missing)?;
                dot += val * y;
            }
            let cost = parent_state.costs().working(p_var)?;
            parent_state.set_reduced(p_var, cost - dot)?;
        }
        if ops > 0 {
            clock.record(clock::CounterFamily::Scan, ops);
        }
        Ok(())
    }
}

fn shift_range(range: row::Clipped, fixed_activity: i128) -> Option<row::Range> {
    let steering = range.steering();
    match (steering.lower.is_steering(), steering.upper.is_steering()) {
        (false, false) => {
            let low = i64::try_from(i128::from(range.lower()).checked_sub(fixed_activity)?).ok()?;
            let up = i64::try_from(i128::from(range.upper()).checked_sub(fixed_activity)?).ok()?;
            if low.abs() > column::Bounds::LIMIT || up.abs() > column::Bounds::LIMIT || low > up {
                return None;
            }
            if low == up {
                Some(row::Range::Equal(low))
            } else {
                row::Range::between(low, up).ok()
            }
        }
        (false, true) => {
            let low = i64::try_from(i128::from(range.lower()).checked_sub(fixed_activity)?).ok()?;
            if low.abs() > column::Bounds::LIMIT {
                return None;
            }
            Some(row::Range::AtLeast(low))
        }
        (true, false) => {
            let up = i64::try_from(i128::from(range.upper()).checked_sub(fixed_activity)?).ok()?;
            if up.abs() > column::Bounds::LIMIT {
                return None;
            }
            Some(row::Range::AtMost(up))
        }
        (true, true) => None,
    }
}
