//! Sparse Markowitz LU factorization with 5-tier diagonal-spread escalation, direct
//! [`milp_core::sparse::Lines`] storage for `L`, [`PeerMatrix`]-backed mutable `U`, and dense
//! trailing partial-pivoting LU.

pub(super) mod active;
mod build;
pub(super) mod dense;
mod select;

use milp_core::clock::RunControl;
use milp_core::coord::LpRow;
use milp_core::index::{CapacityError, IndexVec, Key, PackedOpt, TableKind, define_index_id};
use milp_core::sparse::PeerMatrix;
use milp_core::units::{OpenUnitF64, open_unit_f64};
use milp_core::util::u32_to_usize;

use self::active::{Active, LoadScratch, SchurLimits};
use self::build::PivotState;
pub(super) use self::build::RawLines;
use self::dense::{DenseLimits, DensePivot, DenseSink, DenseTrailingLu};
use super::dd::DdBasis;
use super::eta::EtaArena;
use super::solve::ProbeBufs;
use crate::error::{Error, Stage};
use crate::lp::{FACTOR_CHARGE_FLUSH_FLOPS, Position, charge_factor_flops};
use crate::policy::Policy;

define_index_id! {
    /// Permuted LU elimination step index, distinct from basis slot [`Position`].
    pub(super) struct LuStep;
}

define_index_id! {
    /// Typed rank position in `UpperCore::order` during Forrest-Tomlin row elimination.
    pub(super) struct ElimRank;
}

define_index_id! {
    /// Compact dense trailing-block column coordinate used during sparse-to-dense extraction.
    pub(super) struct DenseCol;
}

/// Diagonal pivot entry paired with its precomputed finite reciprocal.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PivotDiag {
    val: f64,
    inv: f64,
}

impl PivotDiag {
    pub(super) fn new(val: f64) -> Result<Self, Error> {
        let inv = 1.0 / val;
        if !inv.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Factorization,
            });
        }
        Ok(Self { val, inv })
    }

    #[must_use]
    pub(super) const fn val(self) -> f64 {
        self.val
    }

    #[must_use]
    pub(super) const fn inv(self) -> f64 {
        self.inv
    }
}

/// Tier index within a [`MarkowitzLadder`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct MarkowitzTier(usize);

impl MarkowitzTier {
    pub(super) const BASE: Self = Self(0);

    #[must_use]
    pub(super) const fn new(index: usize) -> Self {
        Self(index)
    }

    #[must_use]
    pub(super) const fn get(self) -> usize {
        self.0
    }

    #[must_use]
    pub(super) const fn is_escalated(self) -> bool {
        self.0 > 0
    }

    #[must_use]
    pub(super) const fn decay(self) -> Self {
        Self(self.0.saturating_sub(1))
    }
}

/// Five-tier Markowitz escalation schedule protecting against ill-conditioned growth.
const MARKOWITZ_TIERS: [OpenUnitF64; 5] = [
    open_unit_f64!(0.01),
    open_unit_f64!(0.1),
    open_unit_f64!(0.25),
    open_unit_f64!(0.5),
    open_unit_f64!(0.99),
];

/// Ascending validated Markowitz tolerance ladder starting at the caller's requested tolerance.
#[derive(Clone, Copy, Debug)]
pub(super) struct MarkowitzLadder {
    tiers: [OpenUnitF64; 6],
    len: usize,
}

impl MarkowitzLadder {
    /// Builds the ascending escalation ladder beginning at `requested`.
    #[must_use]
    pub(super) fn from_requested(requested: OpenUnitF64) -> Self {
        let mut tiers = [requested; 6];
        let mut len = 1_usize;
        for &tier in &MARKOWITZ_TIERS {
            if tier.get().total_cmp(&requested.get()).is_gt()
                && let Some(slot) = tiers.get_mut(len)
            {
                *slot = tier;
                len = len.saturating_add(1);
            }
        }
        Self { tiers, len }
    }

    #[must_use]
    pub(super) fn as_slice(&self) -> &[OpenUnitF64] {
        self.tiers.get(..self.len).unwrap_or(&[])
    }

    #[cfg(test)]
    #[must_use]
    pub(super) const fn len(&self) -> usize {
        self.len
    }
}

/// Diagonal spread `max|U_ii| / min|U_ii|` triggering escalation to the next Markowitz tier.
const DIAGONAL_SPREAD_TRIGGER: f64 = 1e8;

/// Forward and inverse permutation pair keyed by [`LuStep`].
#[derive(Clone, Debug)]
pub(super) struct PermPair<K> {
    pub(super) fwd: IndexVec<LuStep, K>,
    pub(super) inv: IndexVec<K, LuStep>,
}

impl<K: Key> Default for PermPair<K> {
    fn default() -> Self {
        Self {
            fwd: IndexVec::new(),
            inv: IndexVec::new(),
        }
    }
}

/// Unit lower-triangular factor `L` stored directly in a synchronized CSC/CSR
/// [`milp_core::sparse::Matrix`].
pub(super) type LowerFactor = milp_core::sparse::Matrix<LuStep, LuStep, f64>;

/// Mutable upper-triangular core `U` backed by [`PeerMatrix`] for O(1) Forrest-Tomlin updates.
#[derive(Clone, Debug)]
pub(super) struct UpperCore {
    pub(super) mat: PeerMatrix<LuStep, LuStep, f64>,
    pub(super) diag: IndexVec<LuStep, PivotDiag>,
    pub(super) order: Vec<PackedOpt<LuStep>>,
    pub(super) rank: IndexVec<LuStep, ElimRank>,
}

impl Default for UpperCore {
    fn default() -> Self {
        Self {
            mat: PeerMatrix::default(),
            diag: IndexVec::new(),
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
            let entry = *self.order.get(read).ok_or(Error::DimensionMismatch)?;
            let Some(step) = entry.get() else {
                continue;
            };
            let rank_raw = u32::try_from(write)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, write))?;
            *self.order.get_mut(write).ok_or(Error::DimensionMismatch)? = entry;
            *self.rank.get_mut(step).ok_or(Error::DimensionMismatch)? = ElimRank::new(rank_raw);
            write = write.saturating_add(1);
        }
        self.order.truncate(write);
        Ok(())
    }
}

/// Precision state and optional basis-column snapshot held by a loaded [`Factorization`].
#[derive(Clone, Debug)]
pub(super) enum FactorPrecisionState {
    F64,
    Dd(DdBasis),
}

/// Immutable factored core shared via `Arc` so probe clones copy only mutable `U` and `etas`.
#[derive(Clone, Debug)]
pub(super) struct LuStaticCore {
    pub(super) row_perm: PermPair<LpRow>,
    pub(super) col_perm: PermPair<Position>,
    pub(super) lower: LowerFactor,
}

/// Complete factored representation `P B Q = L U` plus accumulated Forrest-Tomlin row etas.
#[derive(Clone, Debug)]
pub(super) struct Factorization {
    pub(super) core: std::sync::Arc<LuStaticCore>,
    pub(super) upper: UpperCore,
    pub(super) etas: EtaArena,
    pub(super) initial_nnz: usize,
    pub(super) initial_max_pivot: f64,
    pub(super) max_pivot_entry: f64,
    #[cfg(test)]
    pub(super) active_markowitz_tol: f64,
    pub(super) precision_state: FactorPrecisionState,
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
        self.core
            .lower
            .nnz()
            .saturating_add(self.upper.nnz())
            .saturating_add(self.etas.eta_nnz())
    }

    #[must_use]
    pub(super) const fn is_dd(&self) -> bool {
        matches!(self.precision_state, FactorPrecisionState::Dd(_))
    }

    pub(super) fn dd_basis_mut(&mut self) -> Option<&mut DdBasis> {
        match &mut self.precision_state {
            FactorPrecisionState::F64 => None,
            FactorPrecisionState::Dd(basis) => Some(basis),
        }
    }

    pub(super) fn require_dd_basis(&self) -> Result<&DdBasis, Error> {
        match &self.precision_state {
            FactorPrecisionState::Dd(basis) => Ok(basis),
            FactorPrecisionState::F64 => Err(Error::NumericalFailure {
                stage: Stage::Factorization,
            }),
        }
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
pub(crate) struct LuWork {
    pub(super) basis_cols: RawLines<LpRow>,
    pub(super) build_buf: Vec<(LpRow, f64)>,
    pub(super) active: Active,
    pub(super) pivots: PivotState,
    pub(super) dense: DenseTrailingLu,
    pub(super) raw_lower: RawLines<LpRow>,
    pub(super) raw_upper: RawLines<Position>,
    pub(super) mapped_lower: Vec<(LuStep, f64)>,
    pub(super) spare_upper: Option<PeerMatrix<LuStep, LuStep, f64>>,
    pub(super) row_buf: Vec<(Position, f64)>,
    pub(super) col_buf: Vec<(LpRow, f64)>,
    pub(super) emit_lower: Vec<(LpRow, f64)>,
    pub(super) probe: IndexVec<LuStep, f64>,
    pub(super) probe_resid: Vec<f64>,
    pub(super) load: LoadScratch,
}

impl LuWork {
    /// Creates an empty reusable LU refactorization workspace.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(super) fn build_buffers_mut(&mut self) -> (&mut RawLines<LpRow>, &mut Vec<(LpRow, f64)>) {
        (&mut self.basis_cols, &mut self.build_buf)
    }

    pub(super) const fn basis_cols(&self) -> &RawLines<LpRow> {
        &self.basis_cols
    }

    pub(super) fn basis_nnz(&self) -> usize {
        self.basis_cols.nnz()
    }
}

/// Outcome and telemetry returned by [`Factorization::factorize_tiered`].
pub(super) struct FactorMeta {
    pub(super) result: FactorResult,
    pub(super) tier_used: MarkowitzTier,
}

impl Factorization {
    /// Factorizes `work.basis_cols` (`dim x dim`), starting from `start_tier` and escalating only
    /// on actual pivot growth, singularity, or solve residual failure.
    pub(super) fn factorize_tiered(
        dim: usize,
        policy: &Policy,
        requested_tol: OpenUnitF64,
        start_tier: MarkowitzTier,
        work: &mut LuWork,
        control: &mut RunControl<'_>,
    ) -> Result<FactorMeta, Error> {
        if u32_to_usize(work.basis_cols.line_count()) != dim {
            return Err(Error::DimensionMismatch);
        }
        let ladder = MarkowitzLadder::from_requested(requested_tol);
        let tiers = ladder.as_slice();
        let begin = start_tier.get().min(tiers.len().saturating_sub(1));
        let mut best: Option<(f64, MarkowitzTier, Box<Factorization>)> = None;
        let mut last_singular: Option<SingularInfo> = None;
        let mut last_err: Option<Error> = None;

        for (tier_idx, &tier) in tiers.iter().enumerate().skip(begin) {
            if let Some(stop) = control.check_stop() {
                return Err(Error::LimitReached(stop));
            }
            let tier_id = MarkowitzTier::new(tier_idx);
            let mut pending_flops = 0_u64;
            let tier_res = Self::factorize_single_tier(
                dim,
                policy,
                tier.get(),
                work,
                &mut pending_flops,
                control,
            );
            charge_factor_flops(pending_flops, control)?;
            match tier_res {
                Ok(TierOutcome::Factored {
                    spread,
                    max_initial,
                    factor,
                }) => {
                    let ok = spread.total_cmp(&DIAGONAL_SPREAD_TRIGGER).is_le()
                        || factor.check_probe_residual(
                            dim,
                            &work.basis_cols,
                            max_initial,
                            ProbeBufs {
                                probe: &mut work.probe,
                                resid: &mut work.probe_resid,
                            },
                            control,
                        )?;
                    if ok {
                        return Ok(FactorMeta {
                            result: FactorResult::Factored(factor),
                            tier_used: tier_id,
                        });
                    }
                    if best
                        .as_ref()
                        .is_none_or(|(bs, _, _)| spread.total_cmp(bs).is_lt())
                    {
                        if let Some((_, _, old)) = best.replace((spread, tier_id, factor)) {
                            work.spare_upper = Some(old.upper.mat);
                        }
                    } else {
                        work.spare_upper = Some(factor.upper.mat);
                    }
                }
                Ok(TierOutcome::Singular(info)) => {
                    last_singular = Some(info);
                }
                Err(err @ Error::NumericalFailure { .. }) => {
                    last_err = Some(err);
                }
                Err(other) => return Err(other),
            }
        }

        if let Some((_, tier_used, factor)) = best {
            return Ok(FactorMeta {
                result: FactorResult::Factored(factor),
                tier_used,
            });
        }
        if let Some(info) = last_singular {
            return Ok(FactorMeta {
                result: FactorResult::Singular(info),
                tier_used: MarkowitzTier::new(begin),
            });
        }
        Err(last_err.unwrap_or(Error::NumericalFailure {
            stage: Stage::Factorization,
        }))
    }

    fn factorize_single_tier(
        dim: usize,
        policy: &Policy,
        markowitz_tol: f64,
        work: &mut LuWork,
        pending_flops: &mut u64,
        control: &mut RunControl<'_>,
    ) -> Result<TierOutcome, Error> {
        let dim_u32 =
            u32::try_from(dim).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, dim))?;
        let pivot_tol = policy.pivot_tol();
        let zero_tol = policy.zero_tol();
        let growth_limit = policy.growth_limit();

        work.pivots.reset(dim)?;
        work.active
            .load_from_columns(dim, &work.basis_cols, zero_tol, &mut work.load)?;
        let max_initial = work.active.growth.max_initial;
        let growth_abs_cap = DenseLimits::growth_abs_limit(max_initial, growth_limit);
        let init_nnz = work.basis_cols.nnz();
        work.raw_lower.reset(dim, init_nnz);
        work.raw_upper.reset(dim, init_nnz);

        for step in 0..dim {
            let active_dim = dim.saturating_sub(step);
            let has_singletons =
                work.active.row_deg.head(1).is_some() || work.active.col_deg.head(1).is_some();
            if !has_singletons && DenseTrailingLu::should_switch(active_dim, work.active.live_nnz())
            {
                work.dense
                    .load_from_active(&work.active, &mut work.load.col_map)?;
                let mut dense_pivots: Vec<DensePivot> = Vec::with_capacity(active_dim);
                let sink = DenseSink {
                    raw_lower: &mut work.raw_lower,
                    raw_upper: &mut work.raw_upper,
                    pivots: &mut dense_pivots,
                };
                let limits = DenseLimits {
                    base_step: step,
                    pivot_tol,
                    zero_tol,
                    max_initial,
                    growth_limit,
                };
                let singular = work.dense.factorize_and_emit(
                    limits,
                    &mut work.active.growth.max_seen,
                    pending_flops,
                    control,
                    sink,
                )?;
                for pv in dense_pivots {
                    work.pivots.record_pivot(pv.step, pv.row, pv.col, pv.diag)?;
                }
                if let Some(info) = singular {
                    return Ok(TierOutcome::Singular(info));
                }
                break;
            }

            let Some((piv_row, piv_col, piv_val)) =
                work.active.select_pivot(markowitz_tol, pivot_tol)?
            else {
                let missing_rows = (0..work.active.row_done.len())
                    .map(LpRow::new)
                    .filter(|&r| !work.active.row_done.contains(r))
                    .collect();
                let singular_cols = (0..work.active.col_done.len())
                    .map(Position::new)
                    .filter(|&c| !work.active.col_done.contains(c))
                    .collect();
                return Ok(TierOutcome::Singular(SingularInfo {
                    rank: step,
                    missing_rows,
                    singular_cols,
                }));
            };
            let step_raw = u32::try_from(step)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, step))?;
            work.pivots
                .record_pivot(LuStep::new(step_raw), piv_row, piv_col, piv_val)?;
            work.run_sparse_pivot(
                piv_row,
                piv_col,
                piv_val,
                SchurLimits {
                    zero_tol,
                    growth_abs_cap,
                },
                pending_flops,
            )?;
            if *pending_flops >= FACTOR_CHARGE_FLUSH_FLOPS {
                let charge = *pending_flops;
                *pending_flops = 0;
                charge_factor_flops(charge, control)?;
            }
        }

        let spread = work.pivots.diag_spread();
        let lower = work.build_lower_factor(dim_u32)?;
        let upper = work.build_upper_core(dim)?;
        let initial_nnz = lower.nnz().saturating_add(upper.nnz());
        let factor = Factorization {
            core: std::sync::Arc::new(LuStaticCore {
                row_perm: work.pivots.row_perm.clone(),
                col_perm: work.pivots.col_perm.clone(),
                lower,
            }),
            upper,
            etas: EtaArena::default(),
            initial_nnz,
            initial_max_pivot: work.active.growth.max_seen,
            max_pivot_entry: work.active.growth.max_seen,
            #[cfg(test)]
            active_markowitz_tol: markowitz_tol,
            precision_state: FactorPrecisionState::F64,
        };
        Ok(TierOutcome::Factored {
            spread,
            max_initial,
            factor: Box::new(factor),
        })
    }
}

enum TierOutcome {
    Factored {
        spread: f64,
        max_initial: f64,
        factor: Box<Factorization>,
    },
    Singular(SingularInfo),
}
