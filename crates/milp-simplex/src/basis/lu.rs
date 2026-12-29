//! Sparse Markowitz LU factorization with 5-tier diagonal-spread escalation, direct
//! [`milp_core::sparse::Lines`] storage for `L`, [`PeerMatrix`]-backed mutable `U`, and dense
//! trailing partial-pivoting LU.

mod active;
mod build;
mod dense;
mod select;

use milp_core::clock::RunControl;
use milp_core::coord::LpRow;
use milp_core::index::{CapacityError, IndexVec, Key, TableKind};
use milp_core::util::u32_to_usize;

use self::active::SchurLimits;
#[cfg(test)]
pub(super) use self::active::{Active, DegreeList, LoadScratch};
#[cfg(not(test))]
use self::active::{Active, LoadScratch};
use self::build::PivotState;
pub(super) use self::build::RawLines;
use self::dense::growth_abs_limit;
#[cfg(test)]
pub(super) use self::dense::{DenseLimits, DensePivot, DenseSink, DenseTrailingLu};
#[cfg(not(test))]
use self::dense::{DenseLimits, DensePivot, DenseSink, DenseTrailingLu};
use super::dd::DdBasis;
use super::eta::EtaArena;
use super::peer::PeerMatrix;
use super::solve::ProbeBufs;
use crate::error::{Error, FACTOR_CHARGE_FLUSH_FLOPS, Stage, charge_factor_flops};
use crate::lp::Position;
use crate::policy::Policy;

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
pub(super) type LowerFactor = milp_core::sparse::Matrix<Position, Position, f64>;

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
    pub(super) dd_basis: Option<DdBasis>,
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
    pub(super) mapped_lower: Vec<(Position, f64)>,
    pub(super) spare_upper: Option<PeerMatrix<Position, Position>>,
    pub(super) row_buf: Vec<(Position, f64)>,
    pub(super) col_buf: Vec<(LpRow, f64)>,
    pub(super) emit_lower: Vec<(LpRow, f64)>,
    pub(super) probe: IndexVec<Position, f64>,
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

/// Outcome and telemetry returned by [`Factorization::factorize_tiered`].
pub(super) struct FactorMeta {
    pub(super) result: FactorResult,
    pub(super) tier_used: usize,
}

impl Factorization {
    /// Factorizes `work.basis_cols` (`dim x dim`), starting from `start_tier` and escalating only
    /// on actual pivot growth, singularity, or solve residual failure.
    pub(super) fn factorize_tiered(
        dim: usize,
        policy: &Policy,
        requested_tol: f64,
        start_tier: usize,
        work: &mut LuWork,
        control: &mut RunControl<'_>,
    ) -> Result<FactorMeta, Error> {
        if u32_to_usize(work.basis_cols.line_count()) != dim {
            return Err(Error::DimensionMismatch);
        }
        let (tiers, tier_count) = LuWork::markowitz_tiers(requested_tol);
        let begin = start_tier.min(tier_count.saturating_sub(1));
        let mut best: Option<(f64, usize, Box<Factorization>)> = None;
        let mut last_singular: Option<SingularInfo> = None;
        let mut last_err: Option<Error> = None;

        for (tier_idx, &tier) in tiers.iter().take(tier_count).enumerate().skip(begin) {
            if let Some(stop) = control.check_stop() {
                return Err(Error::LimitReached(stop));
            }
            let mut pending_flops = 0_u64;
            let tier_res =
                Self::factorize_single_tier(dim, policy, tier, work, &mut pending_flops, control);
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
                            tier_used: tier_idx,
                        });
                    }
                    if best
                        .as_ref()
                        .is_none_or(|(bs, _, _)| spread.total_cmp(bs).is_lt())
                    {
                        if let Some((_, _, old)) = best.replace((spread, tier_idx, factor)) {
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
                tier_used: begin,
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
        let growth_abs_cap = growth_abs_limit(max_initial, growth_limit);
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
                .record_pivot(Position::new(step_raw), piv_row, piv_col, piv_val)?;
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
            dd_basis: None,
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
