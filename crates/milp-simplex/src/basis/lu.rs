//! Sparse Markowitz LU factorization with 5-tier diagonal-spread escalation, direct
//! [`milp_core::sparse::Lines`] storage for `L`, [`PeerMatrix`]-backed mutable `U`, and dense
//! trailing partial-pivoting LU.

use milp_core::index::{CapacityError, IndexVec, TableKind};
use milp_core::sparse::Lines;
use milp_core::util::u32_to_usize;

use super::dense::{DenseLimits, DenseSink, DenseTrailingLu};
use super::eta::EtaArena;
use super::lu_active::{Active, LoadScratch, SchurLimits};
use super::lu_build::{PivotState, RawLines, build_lower_factor, build_upper_core};
use super::peer::PeerMatrix;
use crate::types::{Error, LpRow, Policy, Position, Stage};

/// Sentinel placed in `UpperCore::order` when a pivot step is moved to the back on update.
pub(super) const ORDER_TOMBSTONE: Position = Position::new(u32::MAX);

/// Five-tier Markowitz escalation schedule protecting against ill-conditioned growth.
const MARKOWITZ_TIERS: [f64; 5] = [0.01, 0.1, 0.25, 0.5, 0.99];

/// Diagonal spread `max|U_ii| / min|U_ii|` triggering escalation to the next Markowitz tier.
const DIAGONAL_SPREAD_TRIGGER: f64 = 1e8;

/// Forward and inverse permutation pair.
#[derive(Clone, Debug)]
pub(super) struct PermPair<K> {
    pub(super) fwd: IndexVec<Position, K>,
    pub(super) inv: IndexVec<K, Position>,
}

impl<K: milp_core::index::Key> Default for PermPair<K> {
    fn default() -> Self {
        Self {
            fwd: IndexVec::new(),
            inv: IndexVec::new(),
        }
    }
}

/// Unit lower-triangular factor `L` stored directly in synchronized CSC/CSR [`Lines`].
#[derive(Clone, Debug)]
pub(super) struct LowerFactor {
    pub(super) cols: Lines<Position, f64>,
    pub(super) rows: Lines<Position, f64>,
}

/// Mutable upper-triangular core `U` backed by [`PeerMatrix`] for O(1) Forrest-Tomlin updates.
#[derive(Clone, Debug)]
pub(super) struct UpperCore {
    pub(super) mat: PeerMatrix<Position, Position>,
    pub(super) diag: IndexVec<Position, f64>,
    pub(super) diag_inv: IndexVec<Position, f64>,
    pub(super) order: Vec<Position>,
    pub(super) rank: IndexVec<Position, usize>,
}

impl Default for UpperCore {
    fn default() -> Self {
        Self {
            mat: PeerMatrix::default(),
            diag: IndexVec::new(),
            diag_inv: IndexVec::new(),
            order: Vec::new(),
            rank: IndexVec::new(),
        }
    }
}

impl UpperCore {
    #[must_use]
    pub(super) const fn nnz(&self) -> usize {
        self.mat.nnz()
    }

    pub(super) fn compact_order(&mut self) -> Result<(), Error> {
        let mut write = 0_usize;
        for read in 0..self.order.len() {
            let step = *self.order.get(read).ok_or(Error::DimensionMismatch)?;
            if step == ORDER_TOMBSTONE {
                continue;
            }
            *self.order.get_mut(write).ok_or(Error::DimensionMismatch)? = step;
            *self.rank.get_mut(step).ok_or(Error::DimensionMismatch)? = write;
            write = write.saturating_add(1);
        }
        self.order.truncate(write);
        Ok(())
    }
}

/// Complete factored representation `P B Q = L U` plus accumulated Forrest-Tomlin row etas.
#[derive(Clone, Debug)]
pub(super) struct Factorization {
    pub(super) row_perm: PermPair<LpRow>,
    pub(super) col_perm: PermPair<Position>,
    pub(super) lower: LowerFactor,
    pub(super) upper: UpperCore,
    pub(super) etas: EtaArena,
    pub(super) initial_nnz: usize,
    pub(super) max_pivot_entry: f64,
    pub(super) active_markowitz_tol: f64,
}

impl Factorization {
    #[must_use]
    pub(super) fn dim(&self) -> usize {
        self.upper.diag.len()
    }

    #[must_use]
    pub(super) fn eta_count(&self) -> usize {
        self.etas.len()
    }

    #[must_use]
    pub(super) fn current_nnz(&self) -> usize {
        self.lower
            .cols
            .nnz()
            .saturating_add(self.upper.nnz())
            .saturating_add(self.etas.eta_nnz())
    }

    #[must_use]
    pub(super) fn lu_nnz(&self) -> usize {
        self.lower.cols.nnz().saturating_add(self.upper.nnz())
    }

    #[cfg(test)]
    pub(super) fn row_perm_fwd(&self, step: Position) -> Option<LpRow> {
        self.row_perm.fwd.get(step).copied()
    }

    #[cfg(test)]
    pub(super) fn col_perm_fwd(&self, step: Position) -> Option<Position> {
        self.col_perm.fwd.get(step).copied()
    }

    #[cfg(test)]
    pub(super) fn lower_col(&self, step: Position) -> Option<(&[Position], &[f64])> {
        self.lower.cols.line(step.get())
    }

    #[cfg(test)]
    pub(super) fn upper_row(&self, step: Position) -> Option<(&[Position], &[f64])> {
        self.upper.mat.row_entries(step)
    }

    #[cfg(test)]
    pub(super) fn upper_diag(&self, step: Position) -> Option<f64> {
        self.upper.diag.get(step).copied()
    }

    #[cfg(test)]
    pub(super) fn upper_order_len(&self) -> usize {
        self.upper.order.len()
    }
}

/// Rank-deficiency details returned when factorization cannot complete all pivots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SingularInfo {
    pub(super) rank: usize,
    pub(super) missing_rows: Vec<LpRow>,
    pub(super) singular_cols: Vec<Position>,
}

/// Structured outcome of a Markowitz LU factorization attempt.
#[derive(Debug)]
pub(super) enum FactorResult {
    /// Full-rank factorization succeeded.
    Factored(Box<Factorization>),
    /// Matrix is rank-deficient with uncovered rows and dependent basis slots.
    Singular(SingularInfo),
}

/// Reusable workspace for sparse Markowitz LU and dense trailing factorization.
#[derive(Clone, Debug, Default)]
pub(super) struct LuWork {
    basis_cols: RawLines<LpRow>,
    build_buf: Vec<(LpRow, f64)>,
    active: Active,
    pivots: PivotState,
    dense: DenseTrailingLu,
    raw_lower: RawLines<LpRow>,
    raw_upper: RawLines<Position>,
    mapped_lower: Vec<(Position, f64)>,
    spare_upper: Option<PeerMatrix<Position, Position>>,
    row_buf: Vec<(Position, f64)>,
    col_buf: Vec<(LpRow, f64)>,
    emit_lower: Vec<(LpRow, f64)>,
    load: LoadScratch,
}

impl LuWork {
    pub(super) fn build_buffers_mut(&mut self) -> (&mut RawLines<LpRow>, &mut Vec<(LpRow, f64)>) {
        (&mut self.basis_cols, &mut self.build_buf)
    }

    pub(super) fn basis_nnz(&self) -> usize {
        self.basis_cols.nnz()
    }

    #[cfg(test)]
    pub(super) fn basis_cols(&self) -> &RawLines<LpRow> {
        &self.basis_cols
    }

    #[cfg(test)]
    pub(super) fn basis_cols_mut(&mut self) -> &mut RawLines<LpRow> {
        &mut self.basis_cols
    }

    /// Builds the ascending Markowitz escalation ladder starting at `requested` (saturating at
    /// `1.0` so a caller's tolerance is never weakened).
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
}

/// Factorizes `work.basis_cols` (`dim x dim`) using 5-tier diagonal-spread Markowitz escalation.
pub(super) fn factorize_basis(
    dim: usize,
    policy: &Policy,
    requested_tol: f64,
    work: &mut LuWork,
) -> Result<FactorResult, Error> {
    let dim_u32 =
        u32::try_from(dim).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, dim))?;
    if u32_to_usize(work.basis_cols.line_count()) != dim {
        return Err(Error::DimensionMismatch);
    }
    let (tiers, tier_count) = LuWork::markowitz_tiers(requested_tol);
    let mut best: Option<(f64, Box<Factorization>)> = None;
    let mut last_singular: Option<SingularInfo> = None;
    let mut last_err: Option<Error> = None;

    for &tier in tiers.iter().take(tier_count) {
        match factorize_single_tier(dim, dim_u32, policy, tier, work) {
            Ok(TierOutcome::Factored { spread, factor }) => {
                if spread.total_cmp(&DIAGONAL_SPREAD_TRIGGER).is_le() {
                    return Ok(FactorResult::Factored(factor));
                }
                if best
                    .as_ref()
                    .is_none_or(|(bs, _)| spread.total_cmp(bs).is_lt())
                {
                    if let Some((_, old)) = best.replace((spread, factor)) {
                        work.spare_upper = Some(old.upper.mat);
                    }
                } else {
                    work.spare_upper = Some(factor.upper.mat);
                }
            }
            Ok(TierOutcome::Singular(info)) => last_singular = Some(info),
            Err(err @ Error::NumericalFailure { .. }) => last_err = Some(err),
            Err(other) => return Err(other),
        }
    }

    if let Some((_, factor)) = best {
        return Ok(FactorResult::Factored(factor));
    }
    if let Some(info) = last_singular {
        return Ok(FactorResult::Singular(info));
    }
    Err(last_err.unwrap_or(Error::NumericalFailure {
        stage: Stage::Factorization,
    }))
}

enum TierOutcome {
    Factored {
        spread: f64,
        factor: Box<Factorization>,
    },
    Singular(SingularInfo),
}

fn factorize_single_tier(
    dim: usize,
    dim_u32: u32,
    policy: &Policy,
    markowitz_tol: f64,
    work: &mut LuWork,
) -> Result<TierOutcome, Error> {
    let pivot_tol = policy.pivot_tol();
    let zero_tol = policy.zero_tol();
    let growth_limit = policy.growth_limit();

    work.pivots.reset(dim)?;
    work.active
        .load_from_columns(dim, &work.basis_cols, zero_tol, &mut work.load)?;
    let max_initial = work.active.growth.max_initial;
    let init_nnz = work.basis_cols.nnz();
    work.raw_lower.reset(dim, init_nnz);
    work.raw_upper.reset(dim, init_nnz);

    for step in 0..dim {
        let active_dim = dim.saturating_sub(step);
        if DenseTrailingLu::should_switch(active_dim, work.active.live_nnz()) {
            work.dense
                .load_from_active(&work.active, &mut work.load.col_map)?;
            let mut record = |sp, pr, pc, pv| work.pivots.record_pivot(sp, pr, pc, pv);
            let sink = DenseSink {
                raw_lower: &mut work.raw_lower,
                raw_upper: &mut work.raw_upper,
                record_pivot: &mut record,
            };
            let limits = DenseLimits {
                pivot_tol,
                zero_tol,
                max_initial,
                growth_limit,
            };
            if let Some(info) = work.dense.factorize_and_emit(
                step,
                limits,
                &mut work.active.growth.max_seen,
                sink,
            )? {
                return Ok(TierOutcome::Singular(info));
            }
            break;
        }

        let Some((piv_row, piv_col, piv_val)) =
            work.active.select_pivot(markowitz_tol, pivot_tol)?
        else {
            let missing_rows = work
                .active
                .row_done
                .iter()
                .filter_map(|(r, &done)| (!done).then_some(r))
                .collect();
            let singular_cols = work
                .active
                .col_done
                .iter()
                .filter_map(|(c, &done)| (!done).then_some(c))
                .collect();
            return Ok(TierOutcome::Singular(SingularInfo {
                rank: step,
                missing_rows,
                singular_cols,
            }));
        };
        let step_raw =
            u32::try_from(step).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, step))?;
        work.pivots
            .record_pivot(Position::new(step_raw), piv_row, piv_col, piv_val)?;
        run_sparse_pivot(
            work,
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

    let spread = work.pivots.diag_spread();
    let lower = build_lower_factor(
        dim_u32,
        &work.pivots.row_perm.inv,
        &work.raw_lower,
        &mut work.mapped_lower,
    )?;
    let upper = build_upper_core(
        dim,
        &work.pivots,
        &work.raw_upper,
        &mut work.load,
        &mut work.spare_upper,
    )?;
    let initial_nnz = lower.cols.nnz().saturating_add(upper.nnz());
    let factor = Factorization {
        row_perm: work.pivots.row_perm.clone(),
        col_perm: work.pivots.col_perm.clone(),
        lower,
        upper,
        etas: EtaArena::default(),
        initial_nnz,
        max_pivot_entry: work.active.growth.max_seen,
        active_markowitz_tol: markowitz_tol,
    };
    Ok(TierOutcome::Factored {
        spread,
        factor: Box::new(factor),
    })
}

fn run_sparse_pivot(
    work: &mut LuWork,
    piv_row: LpRow,
    piv_col: Position,
    piv_val: f64,
    limits: SchurLimits,
) -> Result<(), Error> {
    work.active.take_pivot_row(
        piv_row,
        piv_col,
        &mut work.row_buf,
        &mut work.load.touched_cols,
    )?;
    work.active.take_pivot_col(
        piv_row,
        piv_col,
        &mut work.col_buf,
        &mut work.load.touched_rows,
    )?;
    let inv_piv = 1.0 / piv_val;
    if !inv_piv.is_finite() {
        return Err(Error::NumericalFailure {
            stage: Stage::Factorization,
        });
    }

    work.emit_lower.clear();
    for &(row, a_ik) in &work.col_buf {
        let mult = a_ik * inv_piv;
        if mult.abs().total_cmp(&limits.zero_tol).is_le() {
            continue;
        }
        work.emit_lower.push((row, mult));
        if !work.row_buf.is_empty() {
            work.active
                .apply_schur_update(row, mult, &work.row_buf, limits)?;
        }
    }
    work.raw_lower.push_line(&work.emit_lower)?;
    work.raw_upper.push_line(&work.row_buf)?;

    work.active
        .update_degrees(&work.load.touched_rows, &work.load.touched_cols);
    work.active.flush_dirty_col_max()
}
