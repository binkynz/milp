//! Presolve workspace ingestion from `model::Model` and emission into `presolve::Presolved`.

use milp_core::index::Key as _;

use crate::model::{self, builder, column, objective, row, term};
use crate::{presolve, session, slot};

impl super::Working {
    pub(in crate::presolve) fn from_model(model: &model::Model) -> super::Working {
        let num_cols = model.columns() as usize;
        let num_rows = model.rows() as usize;
        let num_objs = usize::try_from(model.objectives()).unwrap_or(1).max(1);
        let mut cols = Vec::with_capacity(num_cols);
        for slot in 0..model.columns() {
            let var = slot::Var::from_slot(slot);
            let (lower, upper) = model
                .boxes()
                .get(var)
                .map_or((0, 0), |b| (b.lower(), b.upper()));
            let steering = model
                .column_steering()
                .get(var)
                .copied()
                .unwrap_or(column::Steering::NONE);
            cols.push(super::ColState {
                lower,
                upper,
                steering,
                cost: 0,
                status: super::EntityStatus::Alive,
            });
        }
        if let Some(obj) = model.objective(objective::Id::new(0)) {
            for &(var, cost) in obj {
                if let Some(col) = cols.get_mut(var.slot()) {
                    col.cost = i128::from(cost);
                }
            }
        }
        let mut extra_costs = vec![vec![0_i128; num_cols]; num_objs.saturating_sub(1)];
        for (extra_idx, row_costs) in extra_costs.iter_mut().enumerate() {
            let obj_slot = u32::try_from(extra_idx + 1).unwrap_or(u32::MAX);
            if let Some(obj) = model.objective(objective::Id::new(obj_slot)) {
                for &(var, cost) in obj {
                    if let Some(dst) = row_costs.get_mut(var.slot()) {
                        *dst = i128::from(cost);
                    }
                }
            }
        }
        let extra_len = num_objs.saturating_sub(1);

        let mut rows = Vec::with_capacity(num_rows);
        let mut col_rows: Vec<Vec<u32>> = (0..model.columns())
            .map(|slot| model.by_column().line(slot).map_or(0, |line| line.count()))
            .map(Vec::with_capacity)
            .collect();
        let mut col_deg = vec![0_u32; num_cols];
        for r_slot in 0..model.rows() {
            let row_id = slot::Row::from_slot(r_slot);
            let clipped = model.ranges().get(row_id).copied();
            let (lower, upper) = match clipped {
                Some(c) => {
                    let st = c.steering();
                    let wr = c.written();
                    let lo = if st.lower.is_steering() {
                        wr.lower
                    } else {
                        Some(c.lower())
                    };
                    let hi = if st.upper.is_steering() {
                        wr.upper
                    } else {
                        Some(c.upper())
                    };
                    (lo, hi)
                }
                None => (Some(0), Some(0)),
            };
            let mut entries =
                Vec::with_capacity(model.by_row().line(r_slot).map_or(0, |line| line.count()));
            if let Some(line) = model.by_row().line(r_slot) {
                for (var, coeff) in line {
                    let c_slot = u32::try_from(var.slot()).unwrap_or(u32::MAX);
                    if coeff != 0 {
                        entries.push((c_slot, coeff));
                    }
                }
            }
            if !entries.is_sorted_by(|a, b| a.0 < b.0) {
                entries.sort_unstable_by_key(|&(c, _)| c);
            }
            for &(c_slot, _) in &entries {
                if let Some(list) = col_rows.get_mut(c_slot as usize) {
                    list.push(r_slot);
                }
                if let Some(deg) = col_deg.get_mut(c_slot as usize) {
                    *deg = deg.saturating_add(1);
                }
            }
            rows.push(super::RowState {
                lower,
                upper,
                status: super::EntityStatus::Alive,
                seen: super::RowSeen::default(),
                entries,
            });
        }

        super::Working {
            cols,
            rows,
            col_rows,
            col_deg,
            steps: Vec::new(),
            obj_offset: 0,
            obj_gcd: 1,
            extra_costs,
            extra_offsets: vec![0_i128; extra_len],
            extra_gcds: vec![1_i128; extra_len],
            stats: presolve::Stats::default(),
            pending_fixes: super::PendingFixes::Needed,
        }
    }

    pub(in crate::presolve) fn into_presolved(
        self,
        orig_model: &model::Model,
    ) -> Option<Result<presolve::Presolved, session::InvariantError>> {
        let orig_columns = orig_model.columns();
        let orig_rows = orig_model.rows();
        let mut built = builder::Builder::new();
        let mut col_map = vec![None; self.cols.len()];
        let mut col_ids: Vec<Option<column::Id>> = vec![None; self.cols.len()];

        let mut reduced_columns = Vec::new();
        for (c_idx, col) in self.cols.iter().enumerate() {
            if !col.status.is_alive() {
                continue;
            }
            let bounds = column::Bounds::new(col.lower, col.upper).ok()?;
            let id = if col.steering.any() {
                built.steered(bounds, col.steering).ok()?
            } else {
                built.column(bounds).ok()?
            };
            let cost = i64::try_from(col.cost).ok()?;
            let checked_cost = match cost {
                0 => None,
                nz => Some(term::Coefficient::try_from(nz).ok()?),
            };
            *col_map.get_mut(c_idx)? = Some(id);
            *col_ids.get_mut(c_idx)? = Some(id);
            reduced_columns.push(presolve::ReducedColumn {
                id,
                bounds,
                steering: col.steering,
                cost: checked_cost,
            });
        }

        let mut row_map = vec![None; self.rows.len()];
        let mut reduced_rows = Vec::new();
        for (r_idx, row_state) in self.rows.iter().enumerate() {
            if !row_state.status.is_alive() {
                continue;
            }
            let mut pairs = Vec::with_capacity(row_state.entries.len());
            let mut red_terms = Vec::with_capacity(row_state.entries.len());
            for &(c_u32, coeff) in &row_state.entries {
                if let Some(id) = col_ids.get(c_u32 as usize).copied().flatten() {
                    let checked_coeff = term::Coefficient::try_from(coeff).ok()?;
                    pairs.push((id, coeff));
                    red_terms.push((id, checked_coeff));
                }
            }
            red_terms.sort_unstable_by_key(|&(id, _)| id);
            let terms = term::Terms::from_values(pairs).ok()?;
            let range = match (row_state.lower, row_state.upper) {
                (None, None) => continue,
                (None, Some(upper)) => row::Range::AtMost(upper),
                (Some(lower), None) => row::Range::AtLeast(lower),
                (Some(lower), Some(upper)) if lower == upper => row::Range::Equal(lower),
                (Some(lower), Some(upper)) => row::Range::between(lower, upper).ok()?,
            };
            let row_id = built.row(terms, range).ok()?;
            *row_map.get_mut(r_idx)? = Some(row_id);
            reduced_rows.push(presolve::ReducedRow {
                id: row_id,
                terms: red_terms,
                range,
            });
        }

        let num_objs = self.num_objectives();
        let build_obj_terms =
            |obj_idx: usize| -> Option<Result<term::Terms, session::InvariantError>> {
                let mut pairs = Vec::new();
                for (c_idx, col) in self.cols.iter().enumerate() {
                    if !col.status.is_alive() {
                        continue;
                    }
                    let raw = match self.col_cost(obj_idx, c_idx) {
                        Ok(raw) => raw,
                        Err(fault) => return Some(Err(fault)),
                    };
                    if raw == 0 {
                        continue;
                    }
                    let id = col_ids.get(c_idx).copied().flatten()?;
                    let cost = i64::try_from(raw).ok()?;
                    pairs.push((id, cost));
                }
                term::Terms::from_values(pairs).ok().map(Ok)
            };

        let mut all_terms = Vec::with_capacity(num_objs);
        for obj_idx in 0..num_objs {
            match build_obj_terms(obj_idx)? {
                Ok(terms) => all_terms.push(terms),
                Err(fault) => return Some(Err(fault)),
            }
        }
        let built = built.objectives(all_terms).ok()?.0;

        let mut objective_gcds = Vec::with_capacity(num_objs);
        objective_gcds.push(self.obj_gcd);
        objective_gcds.extend(self.extra_gcds);
        let mut objective_offsets = Vec::with_capacity(num_objs);
        objective_offsets.push(self.obj_offset);
        objective_offsets.extend(self.extra_offsets);

        Some(Ok(presolve::Presolved {
            model: built.build(),
            stack: presolve::PostsolveStack {
                orig_columns,
                orig_rows,
                col_map,
                row_map,
                objective_gcd: self.obj_gcd,
                objective_offset: self.obj_offset,
                objective_gcds,
                objective_offsets,
                steps: self.steps,
            },
            stats: self.stats,
            reduced_columns,
            reduced_rows,
        }))
    }
}
