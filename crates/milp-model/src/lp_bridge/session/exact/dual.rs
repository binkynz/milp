//! Exact rational dual polishing for [`session::LpSession`].

use num_traits::{One as _, Zero as _};

use milp_core::{clock, domain, util};
use milp_exact::{linear, number};
use milp_lp::reconstruct as lp_reconstruct;
use milp_lp::verify as lp_verify;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{bound, model as simplex_model, solve};

use crate::kernel::model;
use crate::lp_bridge::session;
use crate::policy;

const UNMAPPED_SLOT: u32 = u32::MAX;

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
        let maps = ColumnMaps::new(&self.lowered.col_map, km, self.simplex.model())?;
        let cols = self.polish_cols(km, &iterate, &maps)?;
        let rows = self.polish_rows(km, &iterate, &maps)?;
        clock.record_scan(
            cols.active
                .len()
                .saturating_add(rows.spans.len())
                .saturating_add(rows.terms.len())
                .max(1),
        );
        if cols.basic.len() != rows.nonbasic.len() || clock::CancelToken::any_cancelled(cancel) {
            return None;
        }

        let row_views = rows.views();
        let ctx = lp_verify::EvalContext {
            cols: &cols.active,
            rows: &row_views,
            costs_min: &cols.costs_min,
            offset_min: 0,
            col_statuses: &cols.statuses,
            row_statuses: &rows.statuses,
            col_to_basic: &cols.to_basic,
            nonbasic_rows: &rows.nonbasic,
            need_duals: lp_verify::NeedDuals::ScaledOnly,
        };
        let (mut y_nums, mut y_den) =
            solve_basic_duals(&ctx, &cols.basic, (work, polish_start_sub), cancel, clock)?;
        lp_verify::normalize_positive_den(&mut y_nums, &mut y_den);
        let nonbasic_nnz: usize = rows
            .nonbasic
            .iter()
            .filter_map(|&r_slot| row_views.get(r_slot as usize))
            .map(|row| row.terms.len())
            .sum();
        let verify_ops = cols
            .active
            .len()
            .saturating_add(cols.basic.len())
            .saturating_add(nonbasic_nnz)
            .max(1);
        clock.record(
            clock::CounterFamily::CorrectionWide,
            util::sat_u64(verify_ops),
        );

        lp_verify::verify_duals_and_bound(&ctx, &y_nums, &y_den)
    }

    fn polish_cols(
        &self,
        km: &model::Model,
        iterate: &solve::solution::Iterate<'_>,
        maps: &ColumnMaps,
    ) -> Option<PolishCols> {
        let eng_model = self.simplex.model();
        let num_cols = maps.to_kernel.len();
        let mut costs_min = vec![0_i64; num_cols];
        for (cid, cost) in eng_model.costs(self.simplex.active_objective())? {
            *costs_min.get_mut(usize::try_from(cid.get()).ok()?)? = cost;
        }

        let mut cols = PolishCols {
            active: Vec::with_capacity(num_cols),
            statuses: Vec::with_capacity(num_cols),
            to_basic: Vec::with_capacity(num_cols),
            basic: Vec::new(),
            costs_min,
        };
        for (c_idx, &km_u32) in maps.to_kernel.iter().enumerate() {
            if km_u32 == UNMAPPED_SLOT {
                return None;
            }
            let c_u32 = u32::try_from(c_idx).ok()?;
            let eng_col = eng_model.column_id(c_u32)?;
            let spec = km.columns().get(km_u32 as usize)?;
            let built = domain::Bounds::steered(spec.lower, spec.upper).ok()?;
            let steering = eng_model.steering(bound::Target::Column(eng_col))?;
            let bounds = self.simplex.bounds(bound::Target::Column(eng_col))?;
            let status = iterate.status(eng_col)?;
            if status == simplex_snapshot::Status::Basic {
                cols.to_basic.push(u32::try_from(cols.basic.len()).ok()?);
                cols.basic.push(c_u32);
            } else {
                cols.to_basic.push(UNMAPPED_SLOT);
            }
            cols.active.push(lp_verify::ActiveCol {
                lower: bounds.lower(),
                upper: bounds.upper(),
                free_lower: lp_verify::SideFreedom::from_free(
                    steering.lower.is_steering() && bounds.lower() == built.lower(),
                ),
                free_upper: lp_verify::SideFreedom::from_free(
                    steering.upper.is_steering() && bounds.upper() == built.upper(),
                ),
            });
            cols.statuses.push(status);
        }
        Some(cols)
    }

    /// Returns `None` when a deactivated row is nonbasic or a live row has no known source.
    fn polish_rows(
        &self,
        km: &model::Model,
        iterate: &solve::solution::Iterate<'_>,
        maps: &ColumnMaps,
    ) -> Option<PolishRows> {
        let eng_model = self.simplex.model();
        let num_rows = usize::try_from(eng_model.rows()).ok()?;
        let mut rows = PolishRows {
            terms: Vec::with_capacity(usize::try_from(eng_model.nonzeros()).unwrap_or(0)),
            spans: Vec::with_capacity(num_rows),
            statuses: Vec::with_capacity(num_rows),
            nonbasic: Vec::new(),
        };
        for (r_idx, &source) in self.row_sources(num_rows).iter().enumerate() {
            let r_u32 = u32::try_from(r_idx).ok()?;
            let eng_row = eng_model.row_id(r_u32)?;
            let status = iterate.row_status(eng_row)?;
            let start = rows.terms.len();
            let span = if self.simplex.row_deactivated(eng_row) {
                if status != simplex_snapshot::Status::Basic {
                    return None;
                }
                RowSpan {
                    start,
                    end: start,
                    box_lower: 0,
                    box_upper: 0,
                    free_lower: lp_verify::SideFreedom::Free,
                    free_upper: lp_verify::SideFreedom::Free,
                }
            } else {
                self.visit_source_terms(km, source?, |slot, coeff| {
                    let &c_u32 = maps.to_engine.get(slot)?;
                    if c_u32 == UNMAPPED_SLOT {
                        return None;
                    }
                    rows.terms.push((c_u32 as usize, coeff));
                    Some(())
                })?;
                let bounds = self.simplex.bounds(bound::Target::Row(eng_row))?;
                let steering = eng_model.steering(bound::Target::Row(eng_row))?;
                RowSpan {
                    start,
                    end: rows.terms.len(),
                    box_lower: bounds.lower(),
                    box_upper: bounds.upper(),
                    free_lower: lp_verify::SideFreedom::from_free(steering.lower.is_steering()),
                    free_upper: lp_verify::SideFreedom::from_free(steering.upper.is_steering()),
                }
            };
            rows.spans.push(span);
            rows.statuses.push(status);
            if status != simplex_snapshot::Status::Basic {
                rows.nonbasic.push(r_u32);
            }
        }
        Some(rows)
    }
}

/// Slot of every column in the other numbering, `UNMAPPED_SLOT` when it has none.
struct ColumnMaps {
    to_engine: Vec<u32>,
    to_kernel: Vec<u32>,
}

impl ColumnMaps {
    fn new(
        col_map: &[simplex_model::column::Id],
        km: &model::Model,
        eng_model: &simplex_model::Model,
    ) -> Option<Self> {
        let num_cols = usize::try_from(eng_model.columns()).ok()?;
        let mut maps = Self {
            to_engine: vec![UNMAPPED_SLOT; km.num_cols()],
            to_kernel: vec![UNMAPPED_SLOT; num_cols],
        };
        for (km_slot, &sid) in col_map.iter().enumerate() {
            let c_u32 = sid.get();
            let km_u32 = u32::try_from(km_slot).ok()?;
            if c_u32 == UNMAPPED_SLOT || km_u32 == UNMAPPED_SLOT {
                return None;
            }
            *maps.to_kernel.get_mut(usize::try_from(c_u32).ok()?)? = km_u32;
            if let Some(dst) = maps.to_engine.get_mut(km_slot) {
                *dst = c_u32;
            }
        }
        Some(maps)
    }
}

/// Engine columns with their live boxes, basis positions, and minimization costs.
struct PolishCols {
    active: Vec<lp_verify::ActiveCol>,
    statuses: Vec<simplex_snapshot::Status>,
    to_basic: Vec<u32>,
    basic: Vec<u32>,
    costs_min: Vec<i64>,
}

/// Engine rows with their terms in one contiguous buffer.
struct PolishRows {
    terms: Vec<(usize, i64)>,
    spans: Vec<RowSpan>,
    statuses: Vec<simplex_snapshot::Status>,
    nonbasic: Vec<u32>,
}

struct RowSpan {
    start: usize,
    end: usize,
    box_lower: i64,
    box_upper: i64,
    free_lower: lp_verify::SideFreedom,
    free_upper: lp_verify::SideFreedom,
}

impl PolishRows {
    fn views(&self) -> Vec<lp_verify::RowInfo<'_>> {
        self.spans
            .iter()
            .map(|r| lp_verify::RowInfo {
                terms: self.terms.get(r.start..r.end).unwrap_or(&[]),
                range: None,
                box_lower: r.box_lower,
                box_upper: r.box_upper,
                free_lower: r.free_lower,
                free_upper: r.free_upper,
            })
            .collect()
    }
}

/// Solves `B^T y_N = c_B` on what is left of the work budget since `start_sub`.
fn solve_basic_duals(
    ctx: &lp_verify::EvalContext<'_>,
    basic_cols: &[u32],
    (work, start_sub): (policy::DetBudget, u64),
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<(Vec<num_bigint::BigInt>, num_bigint::BigInt)> {
    let k = basic_cols.len();
    let costs = basic_cols
        .iter()
        .map(|&c_slot| ctx.costs_min.get(c_slot as usize).copied())
        .collect::<Option<Vec<i64>>>()?;
    if costs.iter().all(|&cost| cost == 0) {
        return Some((
            vec![num_bigint::BigInt::zero(); k],
            num_bigint::BigInt::one(),
        ));
    }
    let (bt_rows, bt_nnz) = transposed_basis(ctx, k)?;
    let factor_ops = util::sat_u64(k.saturating_add(bt_nnz)).max(1);
    clock.record(clock::CounterFamily::Factorisation, factor_ops);
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return None;
    }

    let spent = clock.spent_sub_ticks().saturating_sub(start_sub);
    let rate = u64::from(clock.weights().rate(clock::CounterFamily::CorrectionWide)).max(1);
    let step_cap = (work.sub_ticks().saturating_sub(spent) / rate).max(1);
    let rhs: Vec<num_bigint::BigInt> = costs.into_iter().map(num_bigint::BigInt::from).collect();
    let Some(solved) = lp_reconstruct::solve_dual_basis_system(
        k,
        &bt_rows,
        &rhs,
        linear::Limit::Steps(step_cap),
        cancel,
    ) else {
        clock.record(clock::CounterFamily::CorrectionWide, factor_ops);
        return None;
    };
    let work_ops =
        super::scaled_solve_ops(solved.markowitz_ops, &solved.solution.1, factor_ops).max(1);
    clock.record(clock::CounterFamily::CorrectionWide, work_ops);
    Some(solved.solution)
}

/// `(nonbasic row index, coefficient)` terms of one basic column.
type TransposedRow = Vec<(u32, i64)>;

/// Rows of `B^T`, one per basic column, with their nonzeros.
fn transposed_basis(
    ctx: &lp_verify::EvalContext<'_>,
    k: usize,
) -> Option<(Vec<TransposedRow>, usize)> {
    let mut counts = vec![0_usize; k];
    for_each_basic_term(ctx, |_, b_slot, _| {
        let count = counts.get_mut(b_slot)?;
        *count = count.saturating_add(1);
        Some(())
    })?;
    let nnz = counts.iter().sum();
    let mut rows: Vec<TransposedRow> = counts.into_iter().map(Vec::with_capacity).collect();
    for_each_basic_term(ctx, |n_idx, b_slot, coeff| {
        rows.get_mut(b_slot)?
            .push((u32::try_from(n_idx).ok()?, coeff));
        Some(())
    })?;
    Some((rows, nnz))
}

/// Visits every non-zero of the nonbasic rows on a basic column as
/// `(nonbasic row index, basic slot, coefficient)`.
#[inline]
fn for_each_basic_term(
    ctx: &lp_verify::EvalContext<'_>,
    mut visit: impl FnMut(usize, usize, i64) -> Option<()>,
) -> Option<()> {
    for (n_idx, &r_slot) in ctx.nonbasic_rows.iter().enumerate() {
        for &(c_idx, coeff) in ctx.rows.get(r_slot as usize)?.terms {
            if coeff == 0 {
                continue;
            }
            let &b_slot = ctx.col_to_basic.get(c_idx)?;
            if b_slot != UNMAPPED_SLOT {
                visit(n_idx, b_slot as usize, coeff)?;
            }
        }
    }
    Some(())
}
