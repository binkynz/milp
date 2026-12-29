//! Portable double-double (`Dd`) iterative refinement for [`super::types::FactorPrecision::Dd`].

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::LpRow;
use milp_core::index::{IndexVec, Key, TableKind};
use milp_core::sparse::Scattered;
use milp_core::units::FiniteF64;
use milp_core::util::{f64_max, f64_min, u32_to_usize, usize_to_u64};

use super::lu::Factorization;
use super::solve::SolveScratch;
use super::types::{Dd, RawLines, RefineVecs};
use crate::error::{Error, Stage};
use crate::lp::Position;

const MAX_REFINE_PASSES: usize = 2;
const REFINE_STOP_TOL: f64 = 1e-14;
const REFINE_PROGRESS_FACTOR: f64 = 0.5;

/// Scaled basis-column snapshot retained inside [`super::Basis`] only for
/// [`super::types::FactorPrecision::Dd`].
#[derive(Clone, Debug)]
pub(super) struct DdBasis {
    cols: IndexVec<Position, Vec<(LpRow, f64)>>,
}

impl DdBasis {
    pub(super) fn from_raw_lines(raw: &RawLines<LpRow>) -> Result<Self, Error> {
        let mut cols = IndexVec::with_capacity(u32_to_usize(raw.line_count()));
        for idx in 0..raw.line_count() {
            let (rows, vals) = raw.line(idx).ok_or(Error::DimensionMismatch)?;
            cols.push(
                rows.iter()
                    .zip(vals)
                    .filter_map(|(&r, &v)| (v != 0.0).then_some((r, v)))
                    .collect(),
            )?;
        }
        Ok(Self { cols })
    }

    pub(super) fn replace_col(
        &mut self,
        pos: Position,
        spike: &Scattered<LpRow, f64>,
    ) -> Result<(), Error> {
        let col = self.cols.get_mut(pos).ok_or(Error::DimensionMismatch)?;
        col.clear();
        col.reserve(spike.touched_count());
        for &row in spike.touched() {
            let val = spike.get(row).ok_or(Error::DimensionMismatch)?;
            if val != 0.0 {
                col.push((row, val));
            }
        }
        Ok(())
    }

    fn dim(&self) -> usize {
        self.cols.len()
    }

    fn nnz(&self) -> usize {
        self.cols.as_slice().iter().map(Vec::len).sum()
    }

    fn col(&self, pos: Position) -> Result<&[(LpRow, f64)], Error> {
        self.cols
            .get(pos)
            .map(Vec::as_slice)
            .ok_or(Error::DimensionMismatch)
    }
}

/// Paired factorization and double-double basis snapshot for iterative refinement.
#[derive(Clone, Copy)]
pub(crate) struct DdSystem<'a> {
    pub(crate) factor: &'a Factorization,
    pub(crate) dd: &'a DdBasis,
}

impl DdBasis {
    /// Refines an `FTRAN` solution when `sys` is `Some` (no-op for `F64` bases).
    pub(crate) fn refine_ftran_opt(
        sys: Option<DdSystem<'_>>,
        rhs: &Scattered<LpRow, f64>,
        x: &mut Scattered<Position, f64>,
        zero_tol: f64,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let Some(sys) = sys else {
            return Ok(());
        };
        Self::refine_ftran(sys, rhs, x, zero_tol, scratch, control)
    }

    /// Refines a `BTRAN` solution when `sys` is `Some` (no-op for `F64` bases).
    pub(crate) fn refine_btran_opt(
        sys: Option<DdSystem<'_>>,
        rhs: &Scattered<Position, f64>,
        y: &mut Scattered<LpRow, f64>,
        zero_tol: f64,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let Some(sys) = sys else {
            return Ok(());
        };
        Self::refine_btran(sys, rhs, y, zero_tol, scratch, control)
    }

    /// Refines an `FTRAN` solution `x` in place using portable double-double residuals.
    pub(crate) fn refine_ftran(
        sys: DdSystem<'_>,
        rhs: &Scattered<LpRow, f64>,
        x: &mut Scattered<Position, f64>,
        zero_tol: f64,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let mut dd_ws = std::mem::take(&mut scratch.dd_refine);
        let result = refine_loop(
            RefineSys {
                factor: sys.factor,
                dd_basis: sys.dd,
                rhs,
                sol: x,
            },
            RefineCfg {
                zero_tol,
                scratch,
                control,
            },
            &mut RefineBufs {
                vecs: &mut dd_ws.vecs,
                res_rhs: &mut dd_ws.res_row,
                delta: &mut dd_ws.delta_pos,
            },
            Self::ftran_residual,
            |fac, dr, dx, ws| fac.ftran_sparse(dr, dx, 0.0, ws),
        );
        scratch.dd_refine = dd_ws;
        result
    }

    /// Refines a `BTRAN` solution `y` in place using portable double-double residuals.
    pub(crate) fn refine_btran(
        sys: DdSystem<'_>,
        rhs: &Scattered<Position, f64>,
        y: &mut Scattered<LpRow, f64>,
        zero_tol: f64,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let mut dd_ws = std::mem::take(&mut scratch.dd_refine);
        let result = refine_loop(
            RefineSys {
                factor: sys.factor,
                dd_basis: sys.dd,
                rhs,
                sol: y,
            },
            RefineCfg {
                zero_tol,
                scratch,
                control,
            },
            &mut RefineBufs {
                vecs: &mut dd_ws.vecs,
                res_rhs: &mut dd_ws.res_pos,
                delta: &mut dd_ws.delta_row,
            },
            Self::btran_residual,
            |fac, dr, dy, ws| {
                ws.ensure_dim(fac.dim())?;
                fac.btran_core(dr, dy, 0.0, &mut ws.work, &mut ws.dfs_btran)
            },
        );
        scratch.dd_refine = dd_ws;
        result
    }
}

struct RefineBufs<'a, R: Key, S: Key> {
    vecs: &'a mut RefineVecs,
    res_rhs: &'a mut Scattered<R, f64>,
    delta: &'a mut Scattered<S, f64>,
}

fn max_abs_dd(vals: &[Dd]) -> Option<FiniteF64> {
    let mut peak = 0.0_f64;
    for &v in vals {
        let m = v.to_f64().abs();
        if !m.is_finite() {
            return None;
        }
        peak = f64_max(peak, m);
    }
    FiniteF64::new(peak).ok()
}

impl DdBasis {
    fn ftran_residual(
        &self,
        rhs: &Scattered<LpRow, f64>,
        x: &[Dd],
        res: &mut [Dd],
    ) -> Result<Option<FiniteF64>, Error> {
        res.fill(Dd::ZERO);
        for &row in rhs.touched() {
            let v = rhs.get(row).ok_or(Error::DimensionMismatch)?;
            if !v.is_finite() {
                return Ok(None);
            }
            *res.get_mut(row.index()).ok_or(Error::DimensionMismatch)? = Dd::from_f64(v);
        }
        for (idx, &xv) in x.iter().enumerate() {
            if xv.is_zero() {
                continue;
            }
            for &(row, a) in self.col(Position::new(TableKind::Rows.check_u32(idx)?))? {
                let slot = res.get_mut(row.index()).ok_or(Error::DimensionMismatch)?;
                *slot = slot.sub(xv.mul_f64(a));
                if !slot.is_finite() {
                    return Ok(None);
                }
            }
        }
        Ok(max_abs_dd(res))
    }

    fn btran_residual(
        &self,
        rhs: &Scattered<Position, f64>,
        y: &[Dd],
        res: &mut [Dd],
    ) -> Result<Option<FiniteF64>, Error> {
        for (idx, slot) in res.iter_mut().take(self.dim()).enumerate() {
            let pos = Position::new(TableKind::Rows.check_u32(idx)?);
            let mut acc = if rhs.is_marked(pos) {
                let v = rhs.get(pos).ok_or(Error::DimensionMismatch)?;
                if !v.is_finite() {
                    return Ok(None);
                }
                Dd::from_f64(v)
            } else {
                Dd::ZERO
            };
            for &(row, a) in self.col(pos)? {
                let yv = *y.get(row.index()).ok_or(Error::DimensionMismatch)?;
                if !yv.is_zero() {
                    acc = acc.sub(yv.mul_f64(a));
                    if !acc.is_finite() {
                        return Ok(None);
                    }
                }
            }
            *slot = acc;
        }
        Ok(max_abs_dd(res))
    }
}

struct RefineSys<'a, R, S> {
    factor: &'a Factorization,
    dd_basis: &'a DdBasis,
    rhs: &'a Scattered<R, f64>,
    sol: &'a mut Scattered<S, f64>,
}

struct RefineCfg<'a, 'b> {
    zero_tol: f64,
    scratch: &'a mut SolveScratch,
    control: &'a mut RunControl<'b>,
}

fn refine_loop<R: Key, S: Key, F, C>(
    sys: RefineSys<'_, R, S>,
    cfg: RefineCfg<'_, '_>,
    bufs: &mut RefineBufs<'_, R, S>,
    residual: F,
    solve_corr: C,
) -> Result<(), Error>
where
    F: Fn(&DdBasis, &Scattered<R, f64>, &[Dd], &mut [Dd]) -> Result<Option<FiniteF64>, Error>,
    C: Fn(
        &Factorization,
        &Scattered<R, f64>,
        &mut Scattered<S, f64>,
        &mut SolveScratch,
    ) -> Result<(), Error>,
{
    let RefineSys {
        factor,
        dd_basis,
        rhs,
        sol,
    } = sys;
    let RefineCfg {
        zero_tol,
        scratch,
        control,
    } = cfg;
    let dim = factor.dim();
    if dd_basis.dim() != dim || u32_to_usize(rhs.len()) != dim || u32_to_usize(sol.len()) != dim {
        return Err(Error::DimensionMismatch);
    }
    let mut rhs_norm = 0.0_f64;
    for &k in rhs.touched() {
        let v = rhs.get(k).ok_or(Error::DimensionMismatch)?.abs();
        if !v.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        rhs_norm = f64_max(rhs_norm, v);
    }
    if rhs.touched_count() == 0 && sol.touched_count() == 0 {
        return Ok(());
    }
    let target = if rhs_norm.total_cmp(&0.0).is_gt() {
        REFINE_STOP_TOL * rhs_norm
    } else {
        REFINE_STOP_TOL
    };
    let len_u32 = TableKind::Rows.check_u32(dim)?;
    let ops = Ops::new(usize_to_u64(dd_basis.nnz().saturating_add(dim).max(1)));
    // Charge the initial double-double residual pass so early-exit Dd solves remain metered.
    control.charge_ops_or_stop(CounterFamily::Engine, ops)?;
    bufs.vecs.cur.clear();
    bufs.vecs.cur.resize(dim, Dd::ZERO);
    bufs.vecs.res.clear();
    bufs.vecs.res.resize(dim, Dd::ZERO);
    for &k in sol.touched() {
        *bufs
            .vecs
            .cur
            .get_mut(k.index())
            .ok_or(Error::DimensionMismatch)? =
            Dd::from_f64(sol.get(k).ok_or(Error::DimensionMismatch)?);
    }
    let Some(mut best_res) =
        residual(dd_basis, rhs, &bufs.vecs.cur, &mut bufs.vecs.res)?.map(FiniteF64::get)
    else {
        return Err(Error::NumericalFailure {
            stage: Stage::Solve,
        });
    };
    if best_res.total_cmp(&target).is_le() {
        return Ok(());
    }
    // Lazily size refinement-only buffers only when an iterative correction pass is required.
    bufs.vecs.cand.resize(dim, Dd::ZERO);
    bufs.vecs.res_cand.resize(dim, Dd::ZERO);
    bufs.res_rhs.ensure_len(len_u32);
    bufs.delta.ensure_len(len_u32);
    let mut improved = false;
    for _ in 0..MAX_REFINE_PASSES {
        control.charge_ops_or_stop(CounterFamily::Engine, ops)?;
        bufs.res_rhs.clear();
        let mut finite_rhs = true;
        for (i, &v) in bufs.vecs.res.iter().enumerate() {
            let f = v.to_f64();
            if !f.is_finite() {
                finite_rhs = false;
                break;
            }
            if f != 0.0 {
                bufs.res_rhs
                    .set(R::from_index(TableKind::Rows.check_u32(i)?), f)?;
            }
        }
        if !finite_rhs || bufs.res_rhs.touched_count() == 0 {
            break;
        }
        match solve_corr(factor, bufs.res_rhs, bufs.delta, scratch) {
            Ok(()) => {}
            Err(Error::NumericalFailure { .. } | Error::SingularBasis) => break,
            Err(other) => return Err(other),
        }
        bufs.vecs.cand.copy_from_slice(&bufs.vecs.cur);
        let mut finite_cand = true;
        for &k in bufs.delta.touched() {
            let d = bufs.delta.get(k).ok_or(Error::DimensionMismatch)?;
            let slot = bufs
                .vecs
                .cand
                .get_mut(k.index())
                .ok_or(Error::DimensionMismatch)?;
            *slot = slot.add(Dd::from_f64(d));
            if !d.is_finite() || !slot.is_finite() {
                finite_cand = false;
                break;
            }
        }
        if !finite_cand {
            break;
        }
        let Some(cand_res) =
            residual(dd_basis, rhs, &bufs.vecs.cand, &mut bufs.vecs.res_cand)?.map(FiniteF64::get)
        else {
            break;
        };
        if cand_res.total_cmp(&best_res).is_ge() {
            break;
        }
        std::mem::swap(&mut bufs.vecs.cur, &mut bufs.vecs.cand);
        std::mem::swap(&mut bufs.vecs.res, &mut bufs.vecs.res_cand);
        let prev = best_res;
        best_res = cand_res;
        improved = true;
        if best_res.total_cmp(&target).is_le()
            || best_res.total_cmp(&(REFINE_PROGRESS_FACTOR * prev)).is_gt()
        {
            break;
        }
    }
    if improved {
        let drop_tol = if rhs_norm.total_cmp(&0.0).is_gt() {
            f64_min(zero_tol, zero_tol * rhs_norm)
        } else {
            zero_tol
        };
        sol.clear();
        for (idx, &v) in bufs.vecs.cur.iter().enumerate() {
            let f = v.to_f64();
            if !f.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            if f.abs().total_cmp(&drop_tol).is_gt() {
                sol.set(S::from_index(TableKind::Rows.check_u32(idx)?), f)?;
            }
        }
    }
    Ok(())
}
