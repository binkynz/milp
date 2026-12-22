//! Exact rational dual polishing for [`session::LpSession`].

use num_traits::{One as _, Zero as _};

use milp_core::{clock, domain};
use milp_exact::{linear, number};
use milp_lp::reconstruct as lp_reconstruct;
use milp_lp::verify as lp_verify;
use milp_simplex::bound;
use milp_simplex::session::snapshot as simplex_snapshot;

use crate::kernel::model;
use crate::lp_bridge::session;
use crate::policy;

const UNMAPPED_SLOT: u32 = u32::MAX;

struct OwnedPolishRow {
    terms_start: usize,
    terms_end: usize,
    box_lower: i64,
    box_upper: i64,
    free_lower: lp_verify::SideFreedom,
    free_upper: lp_verify::SideFreedom,
}

impl session::LpSession {
    /// Computes and certifies an exact rational dual lower bound from the current optimal LP basis
    /// by solving `B^T y_N = c_B` via p-adic lifting with a sparse Markowitz fallback bounded by
    /// `work`.
    pub fn exact_dual_polish(
        &mut self,
        km: &model::Model,
        work: policy::DetBudget,
        clock: &mut clock::DetClock,
        cancel: Option<&clock::CancelToken>,
    ) -> Option<number::Rational> {
        if clock::CancelToken::any_cancelled(cancel)
            || clock.is_frame_expired()
            || !self.simplex.is_optimal()
        {
            return None;
        }
        let polish_start_sub = clock.spent_sub_ticks();

        let iterate = self.simplex.iterate()?;
        let eng_model = self.simplex.model();
        let active_obj = self.simplex.active_objective();
        let num_cols = usize::try_from(eng_model.columns()).ok()?;

        let mut km_slot_to_eng_idx = vec![UNMAPPED_SLOT; km.num_cols()];
        let mut eng_idx_to_km_slot = vec![UNMAPPED_SLOT; num_cols];
        for (km_slot, &sid) in self.lowered.col_map.iter().enumerate() {
            let c_u32 = sid.get();
            let c_idx = usize::try_from(c_u32).ok()?;
            if c_idx >= num_cols || c_u32 == UNMAPPED_SLOT {
                return None;
            }
            let km_u32 = u32::try_from(km_slot).ok()?;
            if km_u32 == UNMAPPED_SLOT {
                return None;
            }
            if let Some(dst) = km_slot_to_eng_idx.get_mut(km_slot) {
                *dst = c_u32;
            }
            if let Some(dst) = eng_idx_to_km_slot.get_mut(c_idx) {
                *dst = km_u32;
            }
        }

        let mut costs_min = vec![0_i64; num_cols];
        for (cid, cost) in eng_model.costs(active_obj)? {
            let c_idx = usize::try_from(cid.get()).ok()?;
            let dst = costs_min.get_mut(c_idx)?;
            *dst = cost;
        }

        let mut cols = Vec::with_capacity(num_cols);
        let mut col_statuses = Vec::with_capacity(num_cols);
        let mut col_to_basic = vec![UNMAPPED_SLOT; num_cols];
        let mut basic_cols = Vec::new();
        for (c_idx, (&km_u32, basic_slot)) in eng_idx_to_km_slot
            .iter()
            .zip(col_to_basic.iter_mut())
            .enumerate()
        {
            if km_u32 == UNMAPPED_SLOT {
                return None;
            }
            let c_u32 = u32::try_from(c_idx).ok()?;
            let eng_col = eng_model.column_id(c_u32)?;
            let col_spec = km.columns().get(km_u32 as usize)?;
            let built_bounds = domain::Bounds::steered(col_spec.lower, col_spec.upper).ok()?;
            let built_steering = eng_model.steering(bound::Target::Column(eng_col))?;
            let bounds = self.simplex.bounds(bound::Target::Column(eng_col))?;
            let status = iterate.status(eng_col)?;
            if status == simplex_snapshot::Status::Basic {
                let b_slot = u32::try_from(basic_cols.len()).ok()?;
                *basic_slot = b_slot;
                basic_cols.push(c_u32);
            }
            cols.push(lp_verify::ActiveCol {
                lower: bounds.lower(),
                upper: bounds.upper(),
                free_lower: lp_verify::SideFreedom::from_free(
                    built_steering.lower.is_steering() && bounds.lower() == built_bounds.lower(),
                ),
                free_upper: lp_verify::SideFreedom::from_free(
                    built_steering.upper.is_steering() && bounds.upper() == built_bounds.upper(),
                ),
            });
            col_statuses.push(status);
        }

        let num_rows = usize::try_from(eng_model.rows()).ok()?;
        let row_sources = self.row_sources(num_rows);
        let mut owned_rows = Vec::with_capacity(num_rows);
        let mut all_terms: Vec<(usize, i64)> =
            Vec::with_capacity(usize::try_from(eng_model.nonzeros()).unwrap_or(0));
        let mut row_statuses = Vec::with_capacity(num_rows);
        let mut nonbasic_rows = Vec::new();

        for (r_idx, &maybe_source) in row_sources.iter().enumerate() {
            let r_u32 = u32::try_from(r_idx).ok()?;
            let eng_row = eng_model.row_id(r_u32)?;
            let status = iterate.row_status(eng_row)?;
            let deactivated = self.simplex.row_deactivated(eng_row);
            let terms_start = all_terms.len();

            let row_entry = if deactivated {
                if status != simplex_snapshot::Status::Basic {
                    return None;
                }
                OwnedPolishRow {
                    terms_start,
                    terms_end: terms_start,
                    box_lower: 0,
                    box_upper: 0,
                    free_lower: lp_verify::SideFreedom::Free,
                    free_upper: lp_verify::SideFreedom::Free,
                }
            } else {
                let source = maybe_source?;
                match source {
                    super::RowSource::Linear(slot) => {
                        for t in km.linear_terms(slot as usize) {
                            if t.coeff == 0 {
                                continue;
                            }
                            let &c_u32 = km_slot_to_eng_idx.get(t.column.slot())?;
                            if c_u32 == UNMAPPED_SLOT {
                                return None;
                            }
                            all_terms.push((c_u32 as usize, t.coeff));
                        }
                    }
                    super::RowSource::Card(slot) => {
                        for col in km.cardinality_columns(slot as usize) {
                            let &c_u32 = km_slot_to_eng_idx.get(col.slot())?;
                            if c_u32 == UNMAPPED_SLOT {
                                return None;
                            }
                            all_terms.push((c_u32 as usize, 1));
                        }
                    }
                    super::RowSource::Dynamic(d_idx) => {
                        let cut = self.cuts.cuts.get(d_idx as usize)?;
                        for &(col, coeff) in &cut.terms {
                            if coeff == 0 {
                                continue;
                            }
                            let &c_u32 = km_slot_to_eng_idx.get(col.slot())?;
                            if c_u32 == UNMAPPED_SLOT {
                                return None;
                            }
                            all_terms.push((c_u32 as usize, coeff));
                        }
                    }
                }
                let bounds = self.simplex.bounds(bound::Target::Row(eng_row))?;
                let st = eng_model.steering(bound::Target::Row(eng_row))?;
                OwnedPolishRow {
                    terms_start,
                    terms_end: all_terms.len(),
                    box_lower: bounds.lower(),
                    box_upper: bounds.upper(),
                    free_lower: lp_verify::SideFreedom::from_free(st.lower.is_steering()),
                    free_upper: lp_verify::SideFreedom::from_free(st.upper.is_steering()),
                }
            };

            owned_rows.push(row_entry);
            row_statuses.push(status);
            if status != simplex_snapshot::Status::Basic {
                nonbasic_rows.push(r_u32);
            }
        }

        let total_nnz = all_terms.len();
        let scan_ops = u64::try_from(
            cols.len()
                .saturating_add(owned_rows.len())
                .saturating_add(total_nnz),
        )
        .unwrap_or(u64::MAX)
        .max(1);
        clock.record(clock::CounterFamily::Scan, scan_ops);

        if basic_cols.len() != nonbasic_rows.len() || clock::CancelToken::any_cancelled(cancel) {
            return None;
        }

        let all_terms_slice = all_terms.as_slice();
        let row_views: Vec<lp_verify::RowInfo<'_>> = owned_rows
            .iter()
            .map(|r| lp_verify::RowInfo {
                terms: all_terms_slice
                    .get(r.terms_start..r.terms_end)
                    .unwrap_or(&[]),
                range: None,
                box_lower: r.box_lower,
                box_upper: r.box_upper,
                free_lower: r.free_lower,
                free_upper: r.free_upper,
            })
            .collect();

        let k = basic_cols.len();
        let mut c_b_rhs: Vec<num_bigint::BigInt> = Vec::with_capacity(k);
        let mut has_nonzero_basic_cost = false;
        for &c_slot in &basic_cols {
            let idx = usize::try_from(c_slot).ok()?;
            let &cost = costs_min.get(idx)?;
            if cost != 0 {
                has_nonzero_basic_cost = true;
            }
            c_b_rhs.push(num_bigint::BigInt::from(cost));
        }
        let (mut y_n_nums, mut y_den, nb_nnz) = if k == 0 || !has_nonzero_basic_cost {
            let nb_nnz: usize = nonbasic_rows
                .iter()
                .filter_map(|&r_slot| {
                    usize::try_from(r_slot)
                        .ok()
                        .and_then(|r_idx| row_views.get(r_idx))
                        .map(|row| row.terms.len())
                })
                .sum();
            (
                vec![num_bigint::BigInt::zero(); k],
                num_bigint::BigInt::one(),
                nb_nnz,
            )
        } else {
            let mut bt_counts = vec![0_u32; k];
            let mut nb_nnz = 0_usize;
            for &r_slot in &nonbasic_rows {
                let row = row_views.get(r_slot as usize)?;
                nb_nnz = nb_nnz.saturating_add(row.terms.len());
                for &(c_idx, coeff) in row.terms {
                    if coeff == 0 {
                        continue;
                    }
                    let &b_slot = col_to_basic.get(c_idx)?;
                    if b_slot == UNMAPPED_SLOT {
                        continue;
                    }
                    let count = bt_counts.get_mut(b_slot as usize)?;
                    *count = count.saturating_add(1);
                }
            }
            let mut bt_rows: Vec<Vec<(u32, i64)>> = bt_counts
                .into_iter()
                .map(|cnt| {
                    if cnt == 0 {
                        Vec::new()
                    } else {
                        Vec::with_capacity(cnt as usize)
                    }
                })
                .collect();
            let mut bt_nnz = 0_usize;
            for (n_idx_usize, &r_slot) in nonbasic_rows.iter().enumerate() {
                let n_idx = u32::try_from(n_idx_usize).ok()?;
                let row = row_views.get(r_slot as usize)?;
                for &(c_idx, coeff) in row.terms {
                    if coeff == 0 {
                        continue;
                    }
                    let &b_slot = col_to_basic.get(c_idx)?;
                    if b_slot == UNMAPPED_SLOT {
                        continue;
                    }
                    bt_rows.get_mut(b_slot as usize)?.push((n_idx, coeff));
                    bt_nnz = bt_nnz.saturating_add(1);
                }
            }
            let factor_ops = u64::try_from(k.saturating_add(bt_nnz))
                .unwrap_or(u64::MAX)
                .max(1);
            clock.record(clock::CounterFamily::Factorisation, factor_ops);

            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return None;
            }
            let polish_spent = clock.spent_sub_ticks().saturating_sub(polish_start_sub);
            let cw_rate =
                u64::from(clock.weights().rate(clock::CounterFamily::CorrectionWide)).max(1);
            let rem_sub = work.sub_ticks().saturating_sub(polish_spent);
            let step_cap = (rem_sub / cw_rate).max(1);
            let Some(res) = lp_reconstruct::solve_dual_basis_system(
                k,
                &bt_rows,
                &c_b_rhs,
                linear::Limit::Steps(step_cap),
                cancel,
            ) else {
                clock.record(clock::CounterFamily::CorrectionWide, factor_ops);
                return None;
            };
            let (mut nums, mut den) = res.solution;
            let work_ops = super::scaled_solve_ops(res.markowitz_ops, &den, factor_ops).max(1);
            clock.record(clock::CounterFamily::CorrectionWide, work_ops);
            lp_verify::normalize_positive_den(&mut nums, &mut den);
            (nums, den, nb_nnz)
        };

        lp_verify::normalize_positive_den(&mut y_n_nums, &mut y_den);
        let verify_ops = u64::try_from(
            cols.len()
                .saturating_add(basic_cols.len())
                .saturating_add(nb_nnz),
        )
        .unwrap_or(u64::MAX)
        .max(1);
        clock.record(clock::CounterFamily::CorrectionWide, verify_ops);

        let eval_ctx = lp_verify::EvalContext {
            cols: &cols,
            rows: &row_views,
            costs_min: &costs_min,
            offset_min: 0,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
            col_to_basic: &col_to_basic,
            nonbasic_rows: &nonbasic_rows,
            need_duals: lp_verify::NeedDuals::ScaledOnly,
        };

        lp_verify::verify_duals_and_bound(&eval_ctx, &y_n_nums, &y_den)
    }
}
