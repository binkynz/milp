//! Exact rational basis vertex reconstruction, exact dual polishing, Farkas ray extraction,
//! and direct sparse linear system helpers for [`session::LpSession`].

use num_traits::{One as _, Zero as _};

use milp_core::{clock, domain, problem};
use milp_exact::{linear, number};
pub use milp_lp::dyadic::DyadicMultiplier;
use milp_lp::reconstruct as lp_reconstruct;
use milp_lp::verify as lp_verify;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{bound, cert};

use super::state;
use crate::kernel::model;
use crate::lp_bridge::session;
use crate::policy;

/// Origin of a live simplex row: a base linear row, a cardinality row, or an active dynamic cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowSource {
    Linear(usize),
    Card(usize),
    Dynamic(usize),
}

/// Origin of one row contributing to an extracted exact Farkas ray.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FarkasRowOrigin {
    /// Model linear constraint index.
    LinearRow(usize),
    /// Model cardinality constraint index.
    CardinalityRow(usize),
    /// Global cutting plane added to the working LP.
    GlobalCut {
        /// Original-column sparse terms `(col, coeff)`.
        terms: Vec<(problem::column::Id, i64)>,
        /// Exact activity bounds for the cut row.
        range: domain::Range,
    },
    /// Node-local row active only in the current subtree.
    NodeLocal {
        /// Original-column sparse terms `(col, coeff)`.
        terms: Vec<(problem::column::Id, i64)>,
        /// Exact activity bounds for the local row.
        range: domain::Range,
    },
}

/// Single row multiplier entry within a [`FarkasRay`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasRayEntry {
    /// Source row corresponding to this multiplier.
    pub origin: FarkasRowOrigin,
    /// Exact dyadic multiplier assigned to the row.
    pub multiplier: DyadicMultiplier,
}

/// Exact Farkas infeasibility ray represented as sparse row multiplier entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasRay {
    /// Sparse list of row origins paired with their exact multipliers.
    pub entries: Vec<FarkasRayEntry>,
}

/// Computes deterministic work operations charged for a scaled exact linear solve.
pub(crate) fn scaled_solve_ops(
    markowitz_ops: u64,
    common_den: &num_bigint::BigInt,
    base_ops: u64,
) -> u64 {
    let lift_steps = (common_den.bits() / 60).max(1);
    markowitz_ops.max(lift_steps.saturating_mul(base_ops))
}

/// Charges a failed or aborted exact basis linear solve to [`clock::CounterFamily::Factorisation`].
pub(crate) fn record_factorisation_failure(
    clock: &mut clock::DetClock,
    limit: linear::Limit,
    base_ops: u64,
) {
    let failed_ops = match limit {
        linear::Limit::Steps(cap) => base_ops.min(cap).max(1),
        linear::Limit::Unlimited | _ => base_ops,
    };
    clock.record(clock::CounterFamily::Factorisation, failed_ops);
}

/// Solves a square [`lp_reconstruct::DirectLinearSystem`] and charges its outcome to `clock`.
pub(crate) fn solve_square_linear_metered(
    system: &lp_reconstruct::DirectLinearSystem,
    unknowns: usize,
    base_ops: u64,
    limit: linear::Limit,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<(Vec<num_bigint::BigInt>, num_bigint::BigInt)> {
    let Some(solved) = system.solve(unknowns, linear::DixonPolicy::AlwaysFirst, limit, cancel)
    else {
        record_factorisation_failure(clock, limit, base_ops);
        return None;
    };
    let (nums, den) = solved.solution;
    clock.record(
        clock::CounterFamily::Factorisation,
        scaled_solve_ops(solved.markowitz_ops, &den, base_ops),
    );
    if den.is_zero() || nums.len() != unknowns {
        return None;
    }

    Some((nums, den))
}

impl session::LpSession {
    /// Reconstructs the exact rational primal vertex of the current simplex basis in canonical
    /// model column order.
    ///
    /// Nonbasic columns rest exactly on the live box side recorded by the basis, and every
    /// nonbasic row (base, cardinality, or active dynamic cut) holds with equality at its live
    /// side. Those tight rows form the square system `B_N x_B = b_N - A_N x_N` over the basic
    /// structural columns, which is solved exactly by p-adic lifting with a sparse Markowitz
    /// fallback bounded by `factor_limit`. The returned point is the exact vertex of the basis;
    /// it is not checked against bounds or constraints here, so callers must verify it before
    /// accepting it as a primal candidate.
    ///
    /// All work is charged to `clock`: one [`clock::CounterFamily::Scan`] unit per column, row,
    /// and tight-row nonzero touched, plus [`clock::CounterFamily::Factorisation`] units for the
    /// exact solve in proportion to the lifting steps or elimination word operations performed.
    pub(crate) fn exact_primal_vertex(
        &self,
        km: &model::Model,
        factor_limit: linear::Limit,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Option<Vec<number::Rational>> {
        if clock::CancelToken::any_cancelled(cancel) {
            return None;
        }
        let iterate = self.simplex.iterate()?;
        let eng_model = self.simplex.model();
        let num_eng_cols = usize::try_from(eng_model.columns()).ok()?;
        let num_rows = usize::try_from(eng_model.rows()).ok()?;
        let num_cols = km.num_cols();
        if self.lowered.col_map.len() != num_cols || num_eng_cols != num_cols {
            return None;
        }

        let mut nonbasic_values: Vec<Option<i64>> = Vec::with_capacity(num_cols);
        let mut basic_index: Vec<Option<usize>> = vec![None; num_cols];
        let mut basic_count = 0_usize;
        for (km_slot, &sid) in self.lowered.col_map.iter().enumerate() {
            let bounds = self.simplex.bounds(bound::Target::Column(sid))?;
            match iterate.status(sid)? {
                simplex_snapshot::Status::Basic => {
                    *basic_index.get_mut(km_slot)? = Some(basic_count);
                    basic_count = basic_count.saturating_add(1);
                    nonbasic_values.push(None);
                }
                simplex_snapshot::Status::Lower => nonbasic_values.push(Some(bounds.lower())),
                simplex_snapshot::Status::Upper => nonbasic_values.push(Some(bounds.upper())),
            }
        }

        let row_sources = self.row_sources(num_rows);
        let mut system = lp_reconstruct::DirectLinearSystem::with_capacity(basic_count);
        let mut tight_nnz = 0_usize;
        let mut pending_scan = u64::try_from(num_cols.saturating_add(num_rows)).unwrap_or(u64::MAX);
        let mut scratch_terms: Vec<(usize, i64)> = Vec::new();
        for (r_idx, source) in row_sources.iter().enumerate() {
            let r_u32 = u32::try_from(r_idx).ok()?;
            let eng_row = eng_model.row_id(r_u32)?;
            let status = iterate.row_status(eng_row)?;
            if status == simplex_snapshot::Status::Basic {
                continue;
            }
            if self.simplex.row_deactivated(eng_row) || system.row_count() >= basic_count {
                clock.record(clock::CounterFamily::Scan, pending_scan.max(1));
                return None;
            }
            let bounds = self.simplex.bounds(bound::Target::Row(eng_row))?;
            let side_value = if status == simplex_snapshot::Status::Lower {
                bounds.lower()
            } else {
                bounds.upper()
            };
            let mut rhs = lp_reconstruct::RhsAcc::new(i128::from(side_value));
            scratch_terms.clear();
            let mut add_term = |slot: usize, coeff: i64| -> Option<()> {
                if coeff == 0 {
                    return Some(());
                }
                match basic_index.get(slot).copied()? {
                    Some(b_idx) => scratch_terms.push((b_idx, coeff)),
                    None => {
                        let value = nonbasic_values.get(slot).copied().flatten()?;
                        rhs.sub_prod(coeff, value);
                    }
                }
                Some(())
            };
            let row_nnz = match (*source)? {
                RowSource::Linear(slot) => {
                    let terms = km.linear_terms(slot);
                    for t in terms {
                        add_term(t.column.slot(), t.coeff)?;
                    }
                    terms.len()
                }
                RowSource::Card(slot) => {
                    let cols = km.cardinality_columns(slot);
                    for col in cols {
                        add_term(col.slot(), 1)?;
                    }
                    cols.len()
                }
                RowSource::Dynamic(d_idx) => {
                    let cut = self.cuts.cuts.get(d_idx)?;
                    for &(col, coeff) in &cut.terms {
                        add_term(col.slot(), coeff)?;
                    }
                    cut.terms.len()
                }
            };
            tight_nnz = tight_nnz.saturating_add(row_nnz);
            pending_scan = pending_scan.saturating_add(u64::try_from(row_nnz).unwrap_or(u64::MAX));
            system.push_row(&scratch_terms, rhs.into_bigint());
        }
        clock.record(clock::CounterFamily::Scan, pending_scan.max(1));
        if system.row_count() != basic_count || clock::CancelToken::any_cancelled(cancel) {
            return None;
        }

        let base_ops = u64::try_from(basic_count.saturating_add(tight_nnz))
            .unwrap_or(u64::MAX)
            .max(1);
        let (numerators, common_den) = if basic_count == 0 {
            (Vec::new(), num_bigint::BigInt::one())
        } else {
            solve_square_linear_metered(
                &system,
                basic_count,
                base_ops,
                factor_limit,
                cancel,
                clock,
            )?
        };

        let mut values = Vec::with_capacity(num_cols);
        let mut numer_iter = numerators.into_iter().enumerate();
        for (slot, fixed) in nonbasic_values.iter().enumerate() {
            match fixed {
                Some(v) => values.push(number::Rational::from(i128::from(*v))),
                None => {
                    let b_idx = basic_index.get(slot).copied().flatten()?;
                    let (expected_idx, numer) = numer_iter.next()?;
                    debug_assert_eq!(expected_idx, b_idx);
                    values.push(lp_reconstruct::rational_from_scaled_numerator(
                        numer,
                        &common_den,
                    )?);
                }
            }
        }

        Some(values)
    }

    fn row_sources(&self, num_rows: usize) -> Vec<Option<RowSource>> {
        let mut sources: Vec<Option<RowSource>> = vec![None; num_rows];
        for (slot, maybe_rid) in self.lowered.linear_row_map.iter().enumerate() {
            if let Some(rid) = maybe_rid
                && let Ok(r_idx) = usize::try_from(rid.get())
                && let Some(dst) = sources.get_mut(r_idx)
            {
                *dst = Some(RowSource::Linear(slot));
            }
        }
        for (slot, maybe_rid) in self.lowered.card_row_map.iter().enumerate() {
            if let Some(rid) = maybe_rid
                && let Ok(r_idx) = usize::try_from(rid.get())
                && let Some(dst) = sources.get_mut(r_idx)
            {
                *dst = Some(RowSource::Card(slot));
            }
        }
        for (d_idx, entry) in self.cuts.cuts.iter().enumerate() {
            if entry.active
                && let Ok(r_idx) = usize::try_from(entry.row.get())
                && let Some(dst) = sources.get_mut(r_idx)
            {
                *dst = Some(RowSource::Dynamic(d_idx));
            }
        }

        sources
    }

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

        let mut km_slot_to_eng_idx: Vec<Option<usize>> = vec![None; km.num_cols()];
        let mut eng_idx_to_km_slot: Vec<Option<usize>> = vec![None; num_cols];
        for (km_slot, &sid) in self.lowered.col_map.iter().enumerate() {
            let c_u32 = sid.get();
            let c_idx = usize::try_from(c_u32).ok()?;
            if c_idx >= num_cols {
                return None;
            }
            if let Some(dst) = km_slot_to_eng_idx.get_mut(km_slot) {
                *dst = Some(c_idx);
            }
            if let Some(dst) = eng_idx_to_km_slot.get_mut(c_idx) {
                *dst = Some(km_slot);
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
        let mut col_to_basic = vec![u32::MAX; num_cols];
        let mut basic_cols = Vec::new();
        for c_idx in 0..num_cols {
            let c_u32 = u32::try_from(c_idx).ok()?;
            let eng_col = eng_model.column_id(c_u32)?;
            let km_slot = eng_idx_to_km_slot.get(c_idx).copied().flatten()?;
            let col_spec = km.columns().get(km_slot)?;
            let built_bounds = domain::Bounds::steered(col_spec.lower, col_spec.upper).ok()?;
            let built_steering = eng_model.steering(bound::Target::Column(eng_col))?;
            let bounds = self.simplex.bounds(bound::Target::Column(eng_col))?;
            let status = iterate.status(eng_col)?;
            if status == simplex_snapshot::Status::Basic {
                let b_slot = u32::try_from(basic_cols.len()).ok()?;
                if let Some(dst) = col_to_basic.get_mut(c_idx) {
                    *dst = b_slot;
                }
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

        struct OwnedPolishRow {
            terms: Vec<(usize, i64)>,
            box_lower: i64,
            box_upper: i64,
            free_lower: lp_verify::SideFreedom,
            free_upper: lp_verify::SideFreedom,
        }

        let mut owned_rows = Vec::with_capacity(num_rows);
        let mut row_statuses = Vec::with_capacity(num_rows);
        let mut nonbasic_rows = Vec::new();
        let mut total_nnz = 0_usize;

        for r_idx in 0..num_rows {
            let r_u32 = u32::try_from(r_idx).ok()?;
            let eng_row = eng_model.row_id(r_u32)?;
            let status = iterate.row_status(eng_row)?;
            let deactivated = self.simplex.row_deactivated(eng_row);

            let row_entry = if deactivated {
                if status != simplex_snapshot::Status::Basic {
                    return None;
                }
                OwnedPolishRow {
                    terms: Vec::new(),
                    box_lower: 0,
                    box_upper: 0,
                    free_lower: lp_verify::SideFreedom::Free,
                    free_upper: lp_verify::SideFreedom::Free,
                }
            } else {
                let source = row_sources.get(r_idx).copied().flatten()?;
                let mut terms = Vec::new();
                match source {
                    RowSource::Linear(slot) => {
                        for t in km.linear_terms(slot) {
                            if t.coeff == 0 {
                                continue;
                            }
                            let c_idx =
                                km_slot_to_eng_idx.get(t.column.slot()).copied().flatten()?;
                            terms.push((c_idx, t.coeff));
                        }
                    }
                    RowSource::Card(slot) => {
                        for col in km.cardinality_columns(slot) {
                            let c_idx = km_slot_to_eng_idx.get(col.slot()).copied().flatten()?;
                            terms.push((c_idx, 1));
                        }
                    }
                    RowSource::Dynamic(d_idx) => {
                        let cut = self.cuts.cuts.get(d_idx)?;
                        for &(col, coeff) in &cut.terms {
                            if coeff == 0 {
                                continue;
                            }
                            let c_idx = km_slot_to_eng_idx.get(col.slot()).copied().flatten()?;
                            terms.push((c_idx, coeff));
                        }
                    }
                }
                let bounds = self.simplex.bounds(bound::Target::Row(eng_row))?;
                let st = eng_model.steering(bound::Target::Row(eng_row))?;
                OwnedPolishRow {
                    terms,
                    box_lower: bounds.lower(),
                    box_upper: bounds.upper(),
                    free_lower: lp_verify::SideFreedom::from_free(st.lower.is_steering()),
                    free_upper: lp_verify::SideFreedom::from_free(st.upper.is_steering()),
                }
            };

            total_nnz = total_nnz.saturating_add(row_entry.terms.len());
            owned_rows.push(row_entry);
            row_statuses.push(status);
            if status != simplex_snapshot::Status::Basic {
                nonbasic_rows.push(r_u32);
            }
        }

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

        let row_views: Vec<lp_verify::RowInfo<'_>> = owned_rows
            .iter()
            .map(|r| lp_verify::RowInfo {
                terms: &r.terms,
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
            let mut bt_rows: Vec<Vec<(u32, i64)>> = vec![Vec::new(); k];
            let mut bt_nnz = 0_usize;
            let mut nb_nnz = 0_usize;
            for (n_idx_usize, &r_slot) in nonbasic_rows.iter().enumerate() {
                let n_idx = u32::try_from(n_idx_usize).ok()?;
                let r_idx = usize::try_from(r_slot).ok()?;
                let row = row_views.get(r_idx)?;
                nb_nnz = nb_nnz.saturating_add(row.terms.len());
                for &(c_idx, coeff) in row.terms {
                    if coeff == 0 {
                        continue;
                    }
                    let &b_slot = col_to_basic.get(c_idx)?;
                    if b_slot == u32::MAX {
                        continue;
                    }
                    let b_idx = usize::try_from(b_slot).ok()?;
                    bt_rows.get_mut(b_idx)?.push((n_idx, coeff));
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
            let work_ops = scaled_solve_ops(res.markowitz_ops, &den, factor_ops).max(1);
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

    pub(super) fn build_farkas_ray(&mut self, farkas: &cert::Farkas) -> Option<FarkasRay> {
        if self.row_origins.is_restricted() {
            return None;
        }
        let mults = farkas.multipliers();
        if mults.is_empty() {
            return None;
        }
        if matches!(
            self.row_origins,
            state::BaseRowOriginMode::UnrestrictedUnbuilt
        ) {
            let base_count = usize::try_from(self.lowered.simplex_model.rows()).unwrap_or(0);
            let mut origins = vec![None; base_count];
            for (slot, maybe_rid) in self.lowered.linear_row_map.iter().enumerate() {
                if let Some(rid) = maybe_rid
                    && let Ok(idx) = usize::try_from(rid.get())
                    && let Some(dst) = origins.get_mut(idx)
                {
                    *dst = Some(session::BaseRowOrigin::Linear(slot));
                }
            }
            for (slot, maybe_rid) in self.lowered.card_row_map.iter().enumerate() {
                if let Some(rid) = maybe_rid
                    && let Ok(idx) = usize::try_from(rid.get())
                    && let Some(dst) = origins.get_mut(idx)
                {
                    *dst = Some(session::BaseRowOrigin::Card(slot));
                }
            }
            self.row_origins = state::BaseRowOriginMode::Unrestricted(origins);
        }
        let state::BaseRowOriginMode::Unrestricted(ref origins) = self.row_origins else {
            return None;
        };
        let mut entries = Vec::with_capacity(mults.len());
        for &(rid, mult) in mults {
            if mult.numerator() == 0 {
                continue;
            }
            let multiplier = DyadicMultiplier::from_simplex(mult)?;
            let origin = if let Ok(idx) = usize::try_from(rid.get())
                && let Some(Some(base)) = origins.get(idx)
            {
                match *base {
                    session::BaseRowOrigin::Linear(slot) => FarkasRowOrigin::LinearRow(slot),
                    session::BaseRowOrigin::Card(slot) => FarkasRowOrigin::CardinalityRow(slot),
                }
            } else {
                let &d_idx = self.cuts.index.get(&rid)?;
                let cut = self.cuts.cuts.get(d_idx).filter(|entry| entry.active)?;
                match cut.scope {
                    session::DynamicCutScope::Global => FarkasRowOrigin::GlobalCut {
                        terms: cut.terms.clone(),
                        range: cut.range,
                    },
                    session::DynamicCutScope::NodeLocal => FarkasRowOrigin::NodeLocal {
                        terms: cut.terms.clone(),
                        range: cut.range,
                    },
                }
            };
            entries.push(FarkasRayEntry { origin, multiplier });
        }

        (!entries.is_empty()).then_some(FarkasRay { entries })
    }
}

#[cfg(test)]
mod tests;
