//! Engine rebuild, steering-box computation, and active column snapshotting for [`solver::LpSolver`].

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use milp_core::{domain, invariant as core_invariant, raw};
use milp_simplex::basis as simplex_basis;
use milp_simplex::model::builder as simplex_builder;
use milp_simplex::{
    bound as simplex_bound, column as simplex_column, engine as simplex_engine, row as simplex_row,
    term as simplex_term,
};

use crate::basis;
use crate::solver;
use crate::solver::{builder, direct, polish, row_scale, verify};

#[derive(Clone, Copy)]
pub(crate) struct UserTrailEntry {
    pub(crate) stamp: u64,
    pub(crate) slot: usize,
    pub(crate) prev: (domain::Endpoint, domain::Endpoint),
}

#[derive(Clone)]
pub(crate) struct PendingRow {
    pub(crate) terms: Vec<(u32, i64)>,
    pub(crate) range: simplex_row::Range,
}

#[derive(Clone, Copy)]
pub(crate) struct ColMeta {
    pub(crate) id: simplex_column::Id,
    pub(crate) initially_free_lower: bool,
    pub(crate) initially_free_upper: bool,
}

impl solver::LpSolver {
    pub(crate) fn row_exceeds_engine_box(
        &self,
        terms: &[(u32, i64)],
        range: simplex_row::Range,
    ) -> bool {
        let (mut min_act, mut max_act) = (0_i128, 0_i128);
        for &(slot, coeff) in terms {
            let Some(meta) = usize::try_from(slot).ok().and_then(|i| self.cols.get(i)) else {
                return false;
            };
            let Some(bounds) = self.engine.bounds(simplex_bound::Target::Column(meta.id)) else {
                return false;
            };
            let c = i128::from(coeff);
            let lo = c.saturating_mul(i128::from(bounds.lower()));
            let hi = c.saturating_mul(i128::from(bounds.upper()));
            min_act = min_act.saturating_add(lo.min(hi));
            max_act = max_act.saturating_add(lo.max(hi));
        }
        match range {
            simplex_row::Range::AtLeast(v) => i128::from(v) > max_act,
            simplex_row::Range::AtMost(v) => i128::from(v) < min_act,
            simplex_row::Range::Equal(v) => i128::from(v) < min_act || i128::from(v) > max_act,
            simplex_row::Range::Between(b) => {
                i128::from(b.lower()) > max_act || i128::from(b.upper()) < min_act
            }
        }
    }

    pub(crate) fn rebuild_with_appended_row(
        &mut self,
        summed: Vec<(u32, i64)>,
        engine_range: simplex_row::Range,
    ) -> Result<(), solver::LpError> {
        let mut pending_rows = self.pending_rows();
        pending_rows.push(PendingRow {
            terms: summed,
            range: engine_range,
        });
        let rhs_mag = builder::range_magnitude(engine_range);
        let (rebuilt_engine, rebuilt_cols, rebuilt_rows) = build_engine_from_state(
            &self.user_bounds,
            &pending_rows,
            &self.costs_min,
            rhs_mag,
            self.options,
        )
        .or_else(|err| match err {
            solver::LpError::UnreachableRow => build_engine_from_state(
                &self.user_bounds,
                &pending_rows,
                &self.costs_min,
                domain::BOUND_LIMIT,
                self.options,
            ),
            other => Err(other),
        })?;
        self.replace_engine(rebuilt_engine, rebuilt_cols, rebuilt_rows);

        Ok(())
    }

    pub(crate) fn pending_rows(&self) -> Vec<PendingRow> {
        self.rows
            .iter()
            .map(|r| PendingRow {
                terms: r.terms.clone(),
                range: r.range,
            })
            .collect()
    }

    pub(crate) fn replace_objective_warm(
        &mut self,
        sense: raw::RawSense,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
    ) -> Result<(), solver::LpError> {
        let raw_obj = builder::sum_lp_terms(self.cols.len(), terms)?;
        let (costs_min, offset_min) = builder::sum_costs_min(self.cols.len(), sense, raw_obj, 0)?;

        let prev_basis = self
            .engine
            .basis(basis::WeightRetention::Discard.to_simplex());
        let mut statuses = Vec::with_capacity(self.cols.len().saturating_add(self.rows.len()));
        for col in &self.cols {
            statuses.push(
                prev_basis
                    .status(col.id)
                    .unwrap_or(simplex_basis::Status::Lower),
            );
        }
        for row in &self.rows {
            statuses.push(
                prev_basis
                    .row_status(row.id)
                    .unwrap_or(simplex_basis::Status::Basic),
            );
        }

        let pending = self.pending_rows();
        let (mut rebuilt_engine, rebuilt_cols, rebuilt_rows) =
            build_engine_from_state(&self.user_bounds, &pending, &costs_min, 0, self.options)?;
        let warm_opt =
            simplex_basis::Snapshot::from_statuses(rebuilt_engine.model(), &statuses).ok();
        if let Some(warm) = warm_opt {
            let _ = rebuilt_engine.load(&warm);
        }

        self.sense = sense;
        self.costs_min = costs_min;
        self.offset_min = offset_min;
        self.replace_engine(rebuilt_engine, rebuilt_cols, rebuilt_rows);

        Ok(())
    }

    pub(crate) fn replace_engine(
        &mut self,
        rebuilt_engine: simplex_engine::Engine,
        rebuilt_cols: Vec<ColMeta>,
        rebuilt_rows: Vec<direct::RowMeta>,
    ) {
        self.pivots_offset = self
            .pivots_offset
            .saturating_add(self.engine.counters().pivots);
        self.engine = rebuilt_engine;
        self.cols = rebuilt_cols;
        self.rows = rebuilt_rows;
        self.engine_gen = self.engine_gen.saturating_add(1);
    }

    pub(crate) fn snapshot_active_columns(
        &self,
    ) -> Result<Vec<verify::ActiveCol>, solver::LpError> {
        self.cols
            .iter()
            .zip(&self.user_bounds)
            .map(|(meta, user)| {
                let active = self
                    .engine
                    .bounds(simplex_bound::Target::Column(meta.id))
                    .ok_or_else(|| {
                        solver::LpError::Invariant(core_invariant::Error::new(
                            &"milp_lp::solver::active_bounds",
                        ))
                    })?;
                Ok(verify::ActiveCol {
                    id: meta.id,
                    lower: active.lower(),
                    upper: active.upper(),
                    free_lower: user.0.is_free(),
                    free_upper: user.1.is_free(),
                })
            })
            .collect()
    }
}

pub(crate) fn build_solver_from_parts(
    user_bounds: Vec<(domain::Endpoint, domain::Endpoint)>,
    pending_rows: Vec<PendingRow>,
    costs_min: Vec<i64>,
    offset_min: i128,
    sense: raw::RawSense,
    options: solver::LpOptions,
) -> Result<solver::LpSolver, solver::LpError> {
    let (engine, cols, rows) =
        build_engine_from_state(&user_bounds, &pending_rows, &costs_min, 0, options)?;

    Ok(solver::LpSolver {
        solver_id: next_solver_id(),
        engine,
        engine_gen: 0,
        pivots_offset: 0,
        sense,
        costs_min,
        offset_min,
        user_bounds,
        user_trail: Vec::new(),
        next_stamp: 1,
        cols,
        rows,
        options,
        rescale: None,
    })
}

pub(crate) fn next_solver_id() -> u64 {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

pub(crate) fn build_engine_from_state(
    user_bounds: &[(domain::Endpoint, domain::Endpoint)],
    pending_rows: &[PendingRow],
    costs_min: &[i64],
    extra_scale: i64,
    options: solver::LpOptions,
) -> Result<(simplex_engine::Engine, Vec<ColMeta>, Vec<direct::RowMeta>), solver::LpError> {
    let steering_boxes = compute_steering_boxes(user_bounds, pending_rows, extra_scale)?;
    let mut sb = simplex_builder::Builder::new();
    let mut col_meta = Vec::with_capacity(user_bounds.len());

    for (&bounds, &boxed) in user_bounds.iter().zip(&steering_boxes) {
        let steering = simplex_column::Steering {
            lower: bounds.0.is_free(),
            upper: bounds.1.is_free(),
        };
        let id = if steering.lower || steering.upper {
            sb.steered(boxed, steering)
        } else {
            sb.column(boxed)
        }
        .map_err(|_| solver::LpError::Overflow)?;
        col_meta.push(ColMeta {
            id,
            initially_free_lower: steering.lower,
            initially_free_upper: steering.upper,
        });
    }

    let mut row_meta = Vec::with_capacity(pending_rows.len());
    for pending in pending_rows {
        let pairs: Vec<(simplex_column::Id, i64)> = pending
            .terms
            .iter()
            .map(|&(slot, coeff)| {
                usize::try_from(slot)
                    .ok()
                    .and_then(|i| col_meta.get(i))
                    .map(|meta| (meta.id, coeff))
                    .ok_or(solver::LpError::UnknownVar(solver::Var::from_slot(slot)))
            })
            .collect::<Result<_, _>>()?;
        let simplex_terms =
            simplex_term::Terms::from_values(pairs).map_err(|_| solver::LpError::Overflow)?;
        let id = sb
            .row(simplex_terms, pending.range)
            .map_err(row_scale::map_builder_row_err)?;
        row_meta.push(direct::RowMeta {
            id,
            terms: pending.terms.clone(),
            range: pending.range,
        });
    }

    let mut obj_pairs = Vec::new();
    for (slot, &min_coeff) in costs_min.iter().enumerate() {
        if min_coeff == 0 {
            continue;
        }
        let col_id = col_meta
            .get(slot)
            .map(|meta| meta.id)
            .ok_or(solver::LpError::Overflow)?;
        obj_pairs.push((col_id, min_coeff));
    }
    let obj_terms =
        simplex_term::Terms::from_values(obj_pairs).map_err(|_| solver::LpError::Overflow)?;
    let (sb, _) = sb
        .lp_objective(obj_terms)
        .map_err(|_| solver::LpError::Overflow)?;
    let settings = polish::build_engine_settings(&options, row_meta.len());
    let engine = simplex_engine::Engine::new(Arc::new(sb.build()), settings);

    Ok((engine, col_meta, row_meta))
}

fn compute_steering_boxes(
    vars: &[(domain::Endpoint, domain::Endpoint)],
    rows: &[PendingRow],
    extra_scale: i64,
) -> Result<Vec<simplex_column::Bounds>, solver::LpError> {
    let mut scale: i64 = 1_000_i64.max(extra_scale.saturating_abs());
    for &(lo, hi) in vars {
        if let Some(l) = lo.finite() {
            scale = scale.max(l.saturating_abs());
        }
        if let Some(u) = hi.finite() {
            scale = scale.max(u.saturating_abs());
        }
    }
    for r in rows {
        scale = scale.max(builder::range_magnitude(r.range));
    }
    let limit = domain::BOUND_LIMIT;
    let span = if extra_scale >= limit {
        limit
    } else {
        scale.saturating_mul(1_000).clamp(1_000_000, limit / 4).max(
            extra_scale
                .saturating_abs()
                .saturating_add(1_000)
                .min(limit),
        )
    };

    vars.iter()
        .map(|&(lo_end, hi_end)| {
            let (lo, hi) = match (lo_end.finite(), hi_end.finite()) {
                (Some(l), Some(u)) => (l, u),
                (Some(l), None) => (l, l.saturating_add(span).min(limit)),
                (None, Some(u)) => (u.saturating_sub(span).max(-limit), u),
                (None, None) => (-span, span),
            };
            simplex_column::Bounds::new(lo, hi).map_err(|_| solver::LpError::Overflow)
        })
        .collect()
}
