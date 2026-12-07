//! Engine rebuild, steering-box computation, and active column snapshotting for [`solver::LpSolver`].

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use milp_core::{domain, invariant as core_invariant, raw, scale};
use milp_simplex::bound as simplex_bound;
use milp_simplex::engine::{
    self as simplex_engine, basis as simplex_basis, trail as simplex_trail,
};
use milp_simplex::model::{
    builder as simplex_builder, column as simplex_column, row as simplex_row, term as simplex_term,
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
    pub(crate) initially_free_lower: verify::SideFreedom,
    pub(crate) initially_free_upper: verify::SideFreedom,
}

/// Immutable solver identity, options, and optional raw coordinate rescaling map.
pub(crate) struct SolverConfig {
    pub(crate) solver_id: u64,
    pub(crate) options: solver::LpOptions,
    pub(crate) rescale: Option<scale::Rescale>,
}

/// Linear objective sense, minimized coefficient vector, and integer offset.
pub(crate) struct ObjectiveSpec {
    pub(crate) sense: raw::RawSense,
    pub(crate) costs_min: Vec<i64>,
    pub(crate) offset_min: i128,
}

/// Active dual simplex engine, lowered column/row mappings, and cumulative pivot offset.
pub(crate) struct EngineRuntime {
    pub(crate) simplex: simplex_engine::Engine,
    pub(crate) generation: u64,
    pub(crate) pivots_offset: u64,
    pub(crate) cols: Vec<ColMeta>,
    pub(crate) rows: Vec<direct::RowMeta>,
}

impl EngineRuntime {
    pub(crate) fn new(
        simplex: simplex_engine::Engine,
        cols: Vec<ColMeta>,
        rows: Vec<direct::RowMeta>,
    ) -> Self {
        Self {
            simplex,
            generation: 0,
            pivots_offset: 0,
            cols,
            rows,
        }
    }

    pub(crate) fn pivots(&self) -> u64 {
        self.pivots_offset
            .saturating_add(self.simplex.counters().pivots)
    }

    pub(crate) fn replace(
        &mut self,
        rebuilt_engine: simplex_engine::Engine,
        rebuilt_cols: Vec<ColMeta>,
        rebuilt_rows: Vec<direct::RowMeta>,
    ) {
        self.pivots_offset = self
            .pivots_offset
            .saturating_add(self.simplex.counters().pivots);
        self.simplex = rebuilt_engine;
        self.cols = rebuilt_cols;
        self.rows = rebuilt_rows;
        self.generation = self.generation.saturating_add(1);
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
}

/// Active domain-endpoint bounds and reversible undo trail for [`solver::LpSolver`].
pub(crate) struct BoundTrail {
    pub(crate) bounds: Vec<(domain::Endpoint, domain::Endpoint)>,
    pub(crate) entries: Vec<UserTrailEntry>,
    pub(crate) next_stamp: u64,
}

impl BoundTrail {
    pub(crate) fn new(bounds: Vec<(domain::Endpoint, domain::Endpoint)>) -> Self {
        Self {
            bounds,
            entries: Vec::new(),
            next_stamp: 1,
        }
    }

    pub(crate) fn mark(
        &self,
        solver_id: u64,
        engine_mark: simplex_trail::Mark,
        engine_gen: u64,
    ) -> solver::Mark {
        solver::Mark {
            solver_id,
            top_stamp: self.entries.last().map_or(0, |e| e.stamp),
            top_len: self.entries.len(),
            engine_mark,
            engine_gen,
        }
    }

    pub(crate) fn validate_mark(&self, solver_id: u64, mark: solver::Mark) -> bool {
        if mark.solver_id != solver_id || mark.top_len > self.entries.len() {
            return false;
        }
        match mark.top_len {
            0 => mark.top_stamp == 0,
            len => self
                .entries
                .get(len.saturating_sub(1))
                .is_some_and(|e| e.stamp == mark.top_stamp),
        }
    }

    pub(crate) fn record_tighten(
        &mut self,
        slot_idx: usize,
        prev: (domain::Endpoint, domain::Endpoint),
        next: (domain::Endpoint, domain::Endpoint),
    ) {
        let stamp = self.next_stamp;
        self.next_stamp = self.next_stamp.saturating_add(1);
        self.entries.push(UserTrailEntry {
            stamp,
            slot: slot_idx,
            prev,
        });
        if let Some(slot) = self.bounds.get_mut(slot_idx) {
            *slot = next;
        }
    }

    pub(crate) fn pop_to(&mut self, target_len: usize) {
        while self.entries.len() > target_len {
            if let Some(entry) = self.entries.pop()
                && let Some(slot) = self.bounds.get_mut(entry.slot)
            {
                *slot = entry.prev;
            }
        }
    }

    pub(crate) fn preview_restored(
        &self,
        target_len: usize,
    ) -> Vec<(domain::Endpoint, domain::Endpoint)> {
        let mut restored = self.bounds.clone();
        for entry in self.entries.iter().skip(target_len).rev() {
            if let Some(slot) = restored.get_mut(entry.slot) {
                *slot = entry.prev;
            }
        }

        restored
    }
}

impl solver::LpSolver {
    pub(crate) fn row_exceeds_engine_box(
        &self,
        terms: &[(u32, i64)],
        range: simplex_row::Range,
    ) -> bool {
        let (mut min_act, mut max_act) = (0_i128, 0_i128);
        for &(slot, coeff) in terms {
            let Some(meta) = usize::try_from(slot)
                .ok()
                .and_then(|i| self.engine.cols.get(i))
            else {
                return false;
            };
            let Some(bounds) = self
                .engine
                .simplex
                .bounds(simplex_bound::Target::Column(meta.id))
            else {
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
        let mut pending_rows = self.engine.pending_rows();
        pending_rows.push(PendingRow {
            terms: summed,
            range: engine_range,
        });
        let rhs_mag = builder::range_magnitude(engine_range);
        let (rebuilt_engine, rebuilt_cols, rebuilt_rows) = build_engine_from_state(
            &self.trail.bounds,
            &pending_rows,
            &self.objective.costs_min,
            rhs_mag,
            self.config.options,
        )
        .or_else(|err| match err {
            solver::LpError::UnreachableRow => build_engine_from_state(
                &self.trail.bounds,
                &pending_rows,
                &self.objective.costs_min,
                domain::BOUND_LIMIT,
                self.config.options,
            ),
            other => Err(other),
        })?;
        self.engine
            .replace(rebuilt_engine, rebuilt_cols, rebuilt_rows);

        Ok(())
    }

    pub(crate) fn replace_objective_warm(
        &mut self,
        sense: raw::RawSense,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
    ) -> Result<(), solver::LpError> {
        let raw_obj = builder::sum_lp_terms(self.engine.cols.len(), terms)?;
        let (costs_min, offset_min) =
            builder::sum_costs_min(self.engine.cols.len(), sense, raw_obj, 0)?;

        let prev_basis = self
            .engine
            .simplex
            .basis(basis::WeightRetention::Discard.to_simplex());
        let mut statuses = Vec::with_capacity(
            self.engine
                .cols
                .len()
                .saturating_add(self.engine.rows.len()),
        );
        for col in &self.engine.cols {
            statuses.push(
                prev_basis
                    .status(col.id)
                    .unwrap_or(simplex_basis::Status::Lower),
            );
        }
        for row in &self.engine.rows {
            statuses.push(
                prev_basis
                    .row_status(row.id)
                    .unwrap_or(simplex_basis::Status::Basic),
            );
        }

        let pending = self.engine.pending_rows();
        let (mut rebuilt_engine, rebuilt_cols, rebuilt_rows) = build_engine_from_state(
            &self.trail.bounds,
            &pending,
            &costs_min,
            0,
            self.config.options,
        )?;
        let warm_opt =
            simplex_basis::Snapshot::from_statuses(rebuilt_engine.model(), &statuses).ok();
        if let Some(warm) = warm_opt {
            let _ = rebuilt_engine.load(&warm);
        }

        self.objective.sense = sense;
        self.objective.costs_min = costs_min;
        self.objective.offset_min = offset_min;
        self.engine
            .replace(rebuilt_engine, rebuilt_cols, rebuilt_rows);

        Ok(())
    }

    pub(crate) fn snapshot_active_columns(
        &self,
    ) -> Result<Vec<verify::ActiveCol>, solver::LpError> {
        self.engine
            .cols
            .iter()
            .zip(&self.trail.bounds)
            .map(|(meta, user)| {
                let active = self
                    .engine
                    .simplex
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
                    free_lower: verify::SideFreedom::from_free(user.0.is_free()),
                    free_upper: verify::SideFreedom::from_free(user.1.is_free()),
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
    let (simplex, cols, rows) =
        build_engine_from_state(&user_bounds, &pending_rows, &costs_min, 0, options)?;

    Ok(solver::LpSolver {
        config: SolverConfig {
            solver_id: next_solver_id(),
            options,
            rescale: None,
        },
        objective: ObjectiveSpec {
            sense,
            costs_min,
            offset_min,
        },
        engine: EngineRuntime::new(simplex, cols, rows),
        trail: BoundTrail::new(user_bounds),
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
        let steering = simplex_column::Steering::of(
            simplex_column::SideRole::from_steering(bounds.0.is_free()),
            simplex_column::SideRole::from_steering(bounds.1.is_free()),
        );
        let id = if steering.any() {
            sb.steered(boxed, steering)
        } else {
            sb.column(boxed)
        }
        .map_err(|_| solver::LpError::Overflow)?;
        col_meta.push(ColMeta {
            id,
            initially_free_lower: verify::SideFreedom::from_free(steering.lower.is_steering()),
            initially_free_upper: verify::SideFreedom::from_free(steering.upper.is_steering()),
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

const MIN_STEERING_SCALE: i64 = 1_000;
const STEERING_SCALE_MULTIPLIER: i64 = 1_000;
const MIN_STEERING_SPAN: i64 = 1_000_000;
const STEERING_EXTRA_MARGIN: i64 = 1_000;

fn compute_steering_boxes(
    vars: &[(domain::Endpoint, domain::Endpoint)],
    rows: &[PendingRow],
    extra_scale: i64,
) -> Result<Vec<simplex_column::Bounds>, solver::LpError> {
    let mut scale: i64 = MIN_STEERING_SCALE.max(extra_scale.saturating_abs());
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
        scale
            .saturating_mul(STEERING_SCALE_MULTIPLIER)
            .clamp(MIN_STEERING_SPAN, limit / 4)
            .max(
                extra_scale
                    .saturating_abs()
                    .saturating_add(STEERING_EXTRA_MARGIN)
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
