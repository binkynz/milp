//! Sparse Markowitz LU factorization with flat peer-indexed arenas, reusable
//! refactor workspace, 5-tier diagonal-spread escalation, and dense trailing
//! partial-pivoting LU.

mod active;
mod dense;

use milp_core::index::IndexVec;
use milp_core::sparse::Lines;
use milp_core::units::Peak;
use milp_core::util::f64_min;

use self::active::{ABSENT, Active, LoadBuffers};
use self::dense::{DenseLimits, DenseTrailingLu, RawFactorSink};
use super::arena::{EtaArena, FlatLines, PeerSlots, Span, SparseSlots};
use super::{FactorGrowth, Factorization, LowerFactor, PermPair, UpperCore};
use crate::error::{Error, Stage, TableKind};
use crate::policy::Numerics;
use crate::slot::{LpRow, Position};

#[cfg(test)]
type SingletonProbe = (
    Option<(LpRow, Position, f64)>,
    bool,
    Option<(LpRow, Position, f64)>,
);

/// Five-tier Markowitz escalation schedule tried before reporting singularity or instability.
const MARKOWITZ_TIERS: [f64; 5] = [0.01, 0.1, 0.25, 0.5, 0.99];

/// Diagonal spread `max|U_ii| / min|U_ii|` triggering Markowitz tier escalation.
const DIAGONAL_SPREAD_TRIGGER: f64 = 1e8;

/// Permutation and diagonal buffers populated during LU elimination.
#[derive(Clone, Debug)]
struct Factors {
    row_perm: PermPair<LpRow>,
    col_perm: PermPair<Position>,
    upper_diag: IndexVec<Position, f64>,
    upper_diag_inv: IndexVec<Position, f64>,
}

impl Default for Factors {
    fn default() -> Factors {
        Factors {
            row_perm: PermPair {
                fwd: IndexVec::new(),
                inv: IndexVec::new(),
            },
            col_perm: PermPair {
                fwd: IndexVec::new(),
                inv: IndexVec::new(),
            },
            upper_diag: IndexVec::new(),
            upper_diag_inv: IndexVec::new(),
        }
    }
}

impl Factors {
    fn reset(&mut self, dim: usize) -> Result<(), Error> {
        self.row_perm.fwd.clear();
        self.row_perm.inv.clear();
        self.col_perm.fwd.clear();
        self.col_perm.inv.clear();
        self.row_perm.fwd.reserve(dim);
        self.row_perm.inv.reserve(dim);
        self.col_perm.fwd.reserve(dim);
        self.col_perm.inv.reserve(dim);
        for idx in 0..dim {
            let row = TableKind::FactorRows.key_from_usize::<LpRow>(idx)?;
            let pos = TableKind::FactorCols.key_from_usize::<Position>(idx)?;
            let _ = self.row_perm.fwd.push(row)?;
            let _ = self.row_perm.inv.push(pos)?;
            let _ = self.col_perm.fwd.push(pos)?;
            let _ = self.col_perm.inv.push(pos)?;
        }
        self.upper_diag.clear();
        self.upper_diag.fill(dim, 0.0);
        self.upper_diag_inv.clear();
        self.upper_diag_inv.fill(dim, 0.0);
        Ok(())
    }

    fn record_pivot(
        &mut self,
        step_pos: Position,
        piv_row: LpRow,
        piv_col: Position,
        piv_val: f64,
    ) -> Result<(), Error> {
        let inv_piv = 1.0 / piv_val;
        if !inv_piv.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::LuPivot,
            });
        }
        *self
            .row_perm
            .fwd
            .get_mut(step_pos)
            .ok_or(Error::DimensionMismatch)? = piv_row;
        *self
            .row_perm
            .inv
            .get_mut(piv_row)
            .ok_or(Error::DimensionMismatch)? = step_pos;
        *self
            .col_perm
            .fwd
            .get_mut(step_pos)
            .ok_or(Error::DimensionMismatch)? = piv_col;
        *self
            .col_perm
            .inv
            .get_mut(piv_col)
            .ok_or(Error::DimensionMismatch)? = step_pos;
        *self
            .upper_diag
            .get_mut(step_pos)
            .ok_or(Error::DimensionMismatch)? = piv_val;
        *self
            .upper_diag_inv
            .get_mut(step_pos)
            .ok_or(Error::DimensionMismatch)? = inv_piv;
        Ok(())
    }

    fn diag_spread(&self) -> f64 {
        if self.upper_diag.is_empty() {
            return 1.0;
        }
        let mut peak = Peak::ZERO;
        let mut min_val = f64::INFINITY;
        for (_, &val) in self.upper_diag.iter() {
            let mag = val.abs();
            peak.raise(mag);
            min_val = f64_min(min_val, mag);
        }
        if min_val.total_cmp(&0.0).is_le() {
            f64::INFINITY
        } else {
            peak.get() / min_val
        }
    }

    fn finalize_permutations(
        &self,
        dim: usize,
        max_pivot_entry: f64,
        raw_lower: &FlatLines<LpRow>,
        raw_upper_rows: &FlatLines<Position>,
        bufs: &mut LoadBuffers,
    ) -> Result<Factorization, Error> {
        let lower = build_lower_factor(dim, &self.row_perm.inv, raw_lower, bufs)?;
        let upper = build_upper_core(dim, self, raw_upper_rows, bufs)?;
        let initial_nnz = lower.cols.nnz().saturating_add(upper.nnz());
        Ok(Factorization {
            row_perm: self.row_perm.clone(),
            col_perm: self.col_perm.clone(),
            lower,
            upper,
            etas: EtaArena::default(),
            growth: FactorGrowth {
                initial_nnz,
                max_pivot_entry,
            },
        })
    }
}

/// Reusable scratch buffers for sparse and dense-trailing LU refactorization.
#[derive(Clone, Debug, Default)]
pub(crate) struct LuWork {
    active: Active,
    factors: Factors,
    raw_lower: FlatLines<LpRow>,
    raw_upper_rows: FlatLines<Position>,
    dense: DenseTrailingLu,
    row_buf: Vec<(Position, f64)>,
    col_buf: Vec<(LpRow, f64)>,
    load: LoadBuffers,
}

impl LuWork {
    /// Builds the ordered Markowitz escalation ladder starting at `requested`, never
    /// lowering a caller's tolerance (including `1.0`).
    pub(super) fn markowitz_tiers(requested: f64) -> ([f64; 6], usize) {
        let mut tiers = [0.0_f64; 6];
        let mut count = 0_usize;
        let start = if !requested.is_finite() || requested <= 0.0 {
            0.01
        } else if requested > 1.0 {
            1.0
        } else {
            requested
        };
        if let Some(slot) = tiers.get_mut(count) {
            *slot = start;
            count = count.saturating_add(1);
        }
        if start >= 1.0 {
            return (tiers, count);
        }
        for &tier in &MARKOWITZ_TIERS {
            if tier.total_cmp(&start).is_gt()
                && let Some(slot) = tiers.get_mut(count)
            {
                *slot = tier;
                count = count.saturating_add(1);
            }
        }
        (tiers, count)
    }

    fn reset(&mut self, dim: usize) -> Result<(), Error> {
        self.factors.reset(dim)?;
        self.raw_lower.reset(dim);
        self.raw_upper_rows.reset(dim);
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn probe_singletons(
        &mut self,
        dim: usize,
        columns: &Lines<LpRow, f64>,
        numerics: &Numerics,
    ) -> Result<SingletonProbe, Error> {
        self.active
            .load_from_columns(dim, columns, numerics.zero_tol().get(), &mut self.load)?;
        let first = self
            .active
            .select_singleton(0.1, numerics.pivot_tol().get())?;
        let still_queued = self.active.has_deg_one_row();
        let second = self
            .active
            .select_singleton(0.1, numerics.pivot_tol().get())?;
        Ok((first, still_queued, second))
    }
}

/// Outcome of a Markowitz LU factorization attempt exposing uncovered rows and
/// dependent basis column slots on rank deficiency for targeted singular-slot repair.
#[derive(Debug)]
pub(crate) enum FactorAttempt {
    Factored(Box<Factorization>),
    Singular {
        rank: usize,
        missing_rows: Vec<LpRow>,
        singular_cols: Vec<Position>,
    },
}

pub(super) fn factorize_with_tol(
    dim: usize,
    columns: &Lines<LpRow, f64>,
    numerics: &Numerics,
    markowitz_tol: f64,
    work: &mut LuWork,
) -> Result<FactorAttempt, Error> {
    let _ = TableKind::FactorDim.checked_len(dim)?;
    let (tiers, tier_count) = LuWork::markowitz_tiers(markowitz_tol);
    let mut best_fact: Option<(f64, Box<Factorization>)> = None;
    let mut last_singular: Option<FactorAttempt> = None;
    let mut last_err: Option<Error> = None;

    for &tier in tiers.iter().take(tier_count) {
        match factorize_single_tier(dim, columns, numerics, tier, work) {
            Ok(TierOutcome::Factored { spread, factor }) => {
                if spread.total_cmp(&DIAGONAL_SPREAD_TRIGGER).is_le() {
                    return Ok(FactorAttempt::Factored(factor));
                }
                let is_better = match &best_fact {
                    None => true,
                    Some((best_spread, _)) => spread.total_cmp(best_spread).is_lt(),
                };
                if is_better {
                    best_fact = Some((spread, factor));
                }
            }
            Ok(TierOutcome::Singular(attempt)) => {
                last_singular = Some(attempt);
            }
            Err(err @ Error::NumericalFailure { .. }) => {
                last_err = Some(err);
            }
            Err(other) => return Err(other),
        }
    }

    if let Some((_, factor)) = best_fact {
        return Ok(FactorAttempt::Factored(factor));
    }
    if let Some(singular) = last_singular {
        return Ok(singular);
    }
    Err(last_err.unwrap_or(Error::NumericalFailure {
        stage: Stage::LuPivot,
    }))
}

enum TierOutcome {
    Factored {
        spread: f64,
        factor: Box<Factorization>,
    },
    Singular(FactorAttempt),
}

#[derive(Clone, Copy)]
struct SchurLimits {
    zero_tol: f64,
    max_initial: f64,
    growth_limit: f64,
}

fn factorize_single_tier(
    dim: usize,
    columns: &Lines<LpRow, f64>,
    numerics: &Numerics,
    markowitz_tol: f64,
    work: &mut LuWork,
) -> Result<TierOutcome, Error> {
    let pivot_tol = numerics.pivot_tol().get();
    let zero_tol = numerics.zero_tol().get();
    let growth_limit = numerics.growth_limit().get();

    work.reset(dim)?;
    work.active
        .load_from_columns(dim, columns, zero_tol, &mut work.load)?;
    let max_initial = work.active.growth.max_initial;

    for step in 0..dim {
        let active_dim = dim.saturating_sub(step);
        if DenseTrailingLu::should_switch(active_dim, work.active.live_nnz()) {
            work.dense.load_from_active(
                &work.active,
                &mut work.load.row_map,
                &mut work.load.col_map,
            )?;
            let limits = DenseLimits {
                pivot_tol,
                zero_tol,
                max_initial,
                growth_limit,
            };
            if let Some(singular) = work.dense.factorize_and_emit(
                step,
                limits,
                &mut work.active.growth.max_seen,
                RawFactorSink {
                    factors: &mut work.factors,
                    raw_lower: &mut work.raw_lower,
                    raw_upper_rows: &mut work.raw_upper_rows,
                },
            )? {
                return Ok(TierOutcome::Singular(singular));
            }
            break;
        }

        let Some((piv_row, piv_col, piv_val)) =
            work.active.select_pivot(markowitz_tol, pivot_tol)?
        else {
            let missing_rows: Vec<LpRow> = work
                .active
                .row_done
                .iter()
                .filter_map(|(r, &done)| (!done).then_some(r))
                .collect();
            let singular_cols: Vec<Position> = work
                .active
                .col_done
                .iter()
                .filter_map(|(c, &done)| (!done).then_some(c))
                .collect();
            return Ok(TierOutcome::Singular(FactorAttempt::Singular {
                rank: step,
                missing_rows,
                singular_cols,
            }));
        };
        let step_pos = TableKind::FactorSteps.key_from_usize::<Position>(step)?;
        work.factors
            .record_pivot(step_pos, piv_row, piv_col, piv_val)?;
        run_sparse_pivot(
            work,
            step_pos,
            piv_row,
            piv_col,
            piv_val,
            SchurLimits {
                zero_tol,
                max_initial,
                growth_limit,
            },
        )?;
    }

    let spread = work.factors.diag_spread();
    let max_seen = work.active.growth.max_seen;
    let factor = work.factors.finalize_permutations(
        dim,
        max_seen,
        &work.raw_lower,
        &work.raw_upper_rows,
        &mut work.load,
    )?;
    Ok(TierOutcome::Factored {
        spread,
        factor: Box::new(factor),
    })
}

fn run_sparse_pivot(
    work: &mut LuWork,
    step_pos: Position,
    piv_row: LpRow,
    piv_col: Position,
    piv_val: f64,
    limits: SchurLimits,
) -> Result<(), Error> {
    take_row_entries(
        &mut work.active,
        piv_row,
        piv_col,
        &mut work.row_buf,
        &mut work.load.cols,
    )?;
    take_col_entries(
        &mut work.active,
        piv_row,
        piv_col,
        &mut work.col_buf,
        &mut work.load.rows,
    )?;
    let inv_piv = 1.0 / piv_val;
    if !inv_piv.is_finite() {
        return Err(Error::NumericalFailure {
            stage: Stage::LuPivot,
        });
    }

    work.raw_lower.begin_slot(step_pos)?;
    if work.row_buf.is_empty() {
        for &(row, a_ik) in &work.col_buf {
            let mult = a_ik * inv_piv;
            if mult.abs().total_cmp(&limits.zero_tol).is_gt() {
                work.raw_lower.push_entry(row, mult);
            }
        }
    } else {
        for &(row, a_ik) in &work.col_buf {
            let mult = a_ik * inv_piv;
            if mult.abs().total_cmp(&limits.zero_tol).is_le() {
                continue;
            }
            work.raw_lower.push_entry(row, mult);
            apply_schur_update(&mut work.active, row, mult, &work.row_buf, limits)?;
        }
    }
    work.raw_lower.finish_slot(step_pos)?;

    work.raw_upper_rows.begin_slot(step_pos)?;
    for &(col, val) in &work.row_buf {
        work.raw_upper_rows.push_entry(col, val);
    }
    work.raw_upper_rows.finish_slot(step_pos)?;

    for &row in &work.load.rows {
        if !work
            .active
            .row_done
            .get(row)
            .copied()
            .ok_or(Error::DimensionMismatch)?
        {
            let deg = work.active.rows.slot_len(row);
            work.active.buckets.set_row(row, deg);
        }
    }
    for &col in &work.load.cols {
        if !work
            .active
            .col_done
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?
        {
            let deg = work.active.cols.slot_len(col);
            work.active.buckets.set_col(col, deg);
        }
    }
    work.active.flush_dirty_col_max()
}

fn take_row_entries(
    active: &mut Active,
    piv_row: LpRow,
    piv_col: Position,
    out: &mut Vec<(Position, f64)>,
    touched_cols: &mut Vec<Position>,
) -> Result<(), Error> {
    *active
        .row_done
        .get_mut(piv_row)
        .ok_or(Error::DimensionMismatch)? = true;
    active.buckets.remove_row(piv_row);
    out.clear();
    touched_cols.clear();
    loop {
        let len = active.rows.slot_len(piv_row);
        if len == 0 {
            break;
        }
        let (col, val) = active.remove_at_row(piv_row, len.saturating_sub(1))?;
        if col != piv_col {
            out.push((col, val));
            touched_cols.push(col);
            let col_max = active.col_max.get(col)?;
            if val.abs().total_cmp(&col_max).is_ge() {
                active.col_max.mark_dirty(col)?;
            }
        }
    }
    Ok(())
}

fn take_col_entries(
    active: &mut Active,
    piv_row: LpRow,
    piv_col: Position,
    out: &mut Vec<(LpRow, f64)>,
    touched_rows: &mut Vec<LpRow>,
) -> Result<(), Error> {
    *active
        .col_done
        .get_mut(piv_col)
        .ok_or(Error::DimensionMismatch)? = true;
    active.buckets.remove_col(piv_col);
    out.clear();
    touched_rows.clear();
    loop {
        let len = active.cols.slot_len(piv_col);
        if len == 0 {
            break;
        }
        let (row, _, r_off) = active.cols.entry(piv_col, len.saturating_sub(1))?;
        let (_, val) = active.remove_at_row(row, r_off)?;
        if row != piv_row {
            out.push((row, val));
            touched_rows.push(row);
        }
    }
    Ok(())
}

fn apply_schur_update(
    active: &mut Active,
    row: LpRow,
    mult: f64,
    row_entries: &[(Position, f64)],
    limits: SchurLimits,
) -> Result<(), Error> {
    let SchurLimits {
        zero_tol,
        max_initial,
        growth_limit,
    } = limits;
    let (r_cols, _) = active.rows.slot(row).ok_or(Error::DimensionMismatch)?;
    for (off, &col) in r_cols.iter().enumerate() {
        *active
            .row_lookup
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = off;
    }

    for &(col, u_kj) in row_entries {
        let lookup_off = active
            .row_lookup
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let prev = if lookup_off == ABSENT {
            0.0
        } else {
            active.rows.entry(row, lookup_off)?.1
        };
        let next = prev - mult * u_kj;
        if !next.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::LuGrowth,
            });
        }
        let mag = next.abs();
        // Overflow-safe ratio check avoids `max_initial * growth_limit` overflowing to +inf.
        if max_initial.total_cmp(&0.0).is_gt()
            && mag.total_cmp(&max_initial).is_gt()
            && (mag / max_initial).total_cmp(&growth_limit).is_gt()
        {
            return Err(Error::NumericalFailure {
                stage: Stage::LuGrowth,
            });
        }
        active.growth.observe(mag);

        if mag.total_cmp(&zero_tol).is_le() {
            if lookup_off != ABSENT {
                let last_off = active.rows.slot_len(row).saturating_sub(1);
                if lookup_off != last_off {
                    let moved_col = active.rows.entry(row, last_off)?.0;
                    *active
                        .row_lookup
                        .get_mut(moved_col)
                        .ok_or(Error::DimensionMismatch)? = lookup_off;
                }
                let _ = active.remove_at_row(row, lookup_off)?;
                *active
                    .row_lookup
                    .get_mut(col)
                    .ok_or(Error::DimensionMismatch)? = ABSENT;
                let col_max = active.col_max.get(col)?;
                if prev.abs().total_cmp(&col_max).is_ge() {
                    active.col_max.mark_dirty(col)?;
                }
            }
        } else if lookup_off != ABSENT {
            let (_, _, peer) = active.rows.entry(row, lookup_off)?;
            active.rows.set_value(row, lookup_off, next)?;
            active.cols.set_value(col, peer, next)?;
            let cur_max = active.col_max.get(col)?;
            if mag.total_cmp(&cur_max).is_gt() {
                active.col_max.set(col, mag)?;
            } else if prev.abs().total_cmp(&cur_max).is_ge() && mag.total_cmp(&prev.abs()).is_lt() {
                active.col_max.mark_dirty(col)?;
            }
        } else {
            let r_off = active.rows.push(row, col, next, 0)?;
            let c_off = active.cols.push(col, row, next, r_off)?;
            active.rows.set_peer(row, r_off, c_off)?;
            *active
                .row_lookup
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = r_off;
            active.col_max.raise(col, mag)?;
        }
    }

    let (r_cols, _) = active.rows.slot(row).ok_or(Error::DimensionMismatch)?;
    for &col in r_cols {
        *active
            .row_lookup
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = ABSENT;
    }
    Ok(())
}

/// Builds packed `L` column and row arenas via counting-sort transpose (zero `sort_by_key`).
fn build_lower_factor(
    dim: usize,
    row_perm_inv: &IndexVec<LpRow, Position>,
    raw_lower: &FlatLines<LpRow>,
    bufs: &mut LoadBuffers,
) -> Result<LowerFactor, Error> {
    let nnz = raw_lower.nnz();
    let mut col_indices = Vec::with_capacity(nnz);
    let col_values = raw_lower.values().to_vec();
    let col_spans: IndexVec<Position, Span> = raw_lower.spans().clone();

    bufs.row_counts.clear();
    bufs.row_counts.resize(dim, 0);
    for &orig_row in raw_lower.indices() {
        let row_step = row_perm_inv
            .get(orig_row)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        col_indices.push(row_step);
        if let Some(rc) = bufs.row_counts.get_mut(row_step.index()) {
            *rc = rc.saturating_add(1);
        }
    }

    let cols = SparseSlots::from_parts(col_indices, col_values, col_spans)?;
    let mut rows = SparseSlots::with_counts(&bufs.row_counts)?;
    for step_idx in 0..dim {
        let step_pos = TableKind::FactorSteps.key_from_usize::<Position>(step_idx)?;
        let (row_steps, vals) = cols.slot(step_pos).ok_or(Error::DimensionMismatch)?;
        for (&row_step, &val) in row_steps.iter().zip(vals) {
            rows.push_within_cap(row_step, step_pos, val)?;
        }
    }
    Ok(LowerFactor { cols, rows })
}

/// Builds packed peer-linked `U` row and column arenas via counting-sort transpose.
fn build_upper_core(
    dim: usize,
    factors: &Factors,
    raw_upper_rows: &FlatLines<Position>,
    bufs: &mut LoadBuffers,
) -> Result<UpperCore, Error> {
    bufs.row_counts.clear();
    bufs.row_counts.resize(dim, 0);
    bufs.col_counts.clear();
    bufs.col_counts.resize(dim, 0);

    for step_idx in 0..dim {
        let step_pos = TableKind::FactorSteps.key_from_usize::<Position>(step_idx)?;
        let (orig_cols, _) = raw_upper_rows
            .slot(step_pos)
            .ok_or(Error::DimensionMismatch)?;
        if let Some(rc) = bufs.row_counts.get_mut(step_idx) {
            *rc = orig_cols.len();
        }
        for &orig_col in orig_cols {
            let col_step = factors
                .col_perm
                .inv
                .get(orig_col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if let Some(cc) = bufs.col_counts.get_mut(col_step.index()) {
                *cc = cc.saturating_add(1);
            }
        }
    }

    let mut rows: PeerSlots<Position, Position> = PeerSlots::with_counts(&bufs.row_counts)?;
    let mut cols: PeerSlots<Position, Position> = PeerSlots::with_counts(&bufs.col_counts)?;
    for step_idx in 0..dim {
        let step_pos = TableKind::FactorSteps.key_from_usize::<Position>(step_idx)?;
        let (orig_cols, vals) = raw_upper_rows
            .slot(step_pos)
            .ok_or(Error::DimensionMismatch)?;
        for (&orig_col, &val) in orig_cols.iter().zip(vals) {
            let col_step = factors
                .col_perm
                .inv
                .get(orig_col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let r_off = rows.push_within_cap(step_pos, col_step, val, 0)?;
            let c_off = cols.push_within_cap(col_step, step_pos, val, r_off)?;
            rows.set_peer(step_pos, r_off, c_off)?;
        }
    }

    let mut order: Vec<Position> = Vec::with_capacity(dim);
    let mut rank: IndexVec<Position, usize> = IndexVec::with_capacity(dim);
    for idx in 0..dim {
        order.push(TableKind::FactorOrder.key_from_usize::<Position>(idx)?);
        let _ = rank.push(idx)?;
    }

    Ok(UpperCore {
        rows,
        cols,
        diag: factors.upper_diag.clone(),
        diag_inv: factors.upper_diag_inv.clone(),
        order,
        rank,
    })
}
