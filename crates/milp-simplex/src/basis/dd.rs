//! Portable IEEE-754 double-double (`Dd`) arithmetic for exact error-free transformations.
//!
//! [`Dd::two_prod`] relies on IEEE-754 [`f64::mul_add`], which uses exact software/libm `fma` when
//! hardware FMA is absent and therefore avoids Veltkamp/Dekker splitting overflow.

/// Portable IEEE-754 double-double number representing `hi + lo`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    pub(super) const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    #[must_use]
    pub(super) const fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    #[must_use]
    pub(super) const fn hi(self) -> f64 {
        self.hi
    }

    #[must_use]
    pub(super) const fn lo(self) -> f64 {
        self.lo
    }

    #[must_use]
    pub(super) fn to_f64(self) -> f64 {
        self.hi() + self.lo()
    }

    #[must_use]
    pub(super) const fn is_finite(self) -> bool {
        self.hi().is_finite() && self.lo().is_finite()
    }

    #[must_use]
    pub(super) fn is_zero(self) -> bool {
        self.hi == 0.0 && self.lo == 0.0
    }

    /// Exact Knuth 6-flop error-free transformation for `a + b`.
    #[must_use]
    pub(super) fn two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let v = s - a;
        Self {
            hi: s,
            lo: (a - (s - v)) + (b - v),
        }
    }

    /// Fast 3-flop error-free transformation for `a + b` when `|a| >= |b|`.
    #[must_use]
    pub(super) fn quick_two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        Self {
            hi: s,
            lo: b - (s - a),
        }
    }

    /// Exact error-free transformation for `a * b` using IEEE-754 [`f64::mul_add`] (hardware FMA
    /// when available, exact software fallback otherwise).
    #[must_use]
    pub(super) fn two_prod(a: f64, b: f64) -> Self {
        let p = a * b;
        Self {
            hi: p,
            lo: a.mul_add(b, -p),
        }
    }

    #[must_use]
    pub(super) fn add(self, rhs: Self) -> Self {
        let s = Self::two_sum(self.hi, rhs.hi);
        let t = Self::two_sum(self.lo, rhs.lo);
        let v = Self::two_sum(s.hi, s.lo + t.hi);
        Self::two_sum(v.hi, v.lo + t.lo)
    }

    #[must_use]
    pub(super) fn sub(self, rhs: Self) -> Self {
        self.add(Self {
            hi: -rhs.hi,
            lo: -rhs.lo,
        })
    }

    #[must_use]
    pub(super) fn mul_f64(self, rhs: f64) -> Self {
        let p = Self::two_prod(self.hi, rhs);
        Self::quick_two_sum(p.hi, p.lo + self.lo * rhs)
    }
}

// --- Double-double iterative refinement ---

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::LpRow;
use milp_core::index::{IndexVec, Key, TableKind};
use milp_core::sparse::Scattered;
use milp_core::units::FiniteF64;
use milp_core::util::{f64_max, f64_min, u32_to_usize, usize_to_u64};

use super::lu::{Factorization, RawLines};
use super::solve::SolveScratch;
use crate::error::{Error, Stage};
use crate::lp::Position;

const MAX_REFINE_PASSES: usize = 2;
const REFINE_STOP_TOL: f64 = 1e-14;
const REFINE_PROGRESS_FACTOR: f64 = 0.5;

/// Scaled basis-column snapshot retained inside [`Factorization`] only for
/// [`super::pivot::FactorPrecision::Dd`].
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

impl Factorization {
    pub(super) fn require_dd_basis(&self) -> Result<&DdBasis, Error> {
        self.dd_basis.as_ref().ok_or(Error::NumericalFailure {
            stage: Stage::Factorization,
        })
    }

    /// Refines an `FTRAN` solution `x` in place using portable double-double residuals.
    pub(crate) fn refine_ftran(
        &self,
        rhs: &Scattered<LpRow, f64>,
        x: &mut Scattered<Position, f64>,
        zero_tol: f64,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let dd_basis = self.require_dd_basis()?;
        let mut dd_ws = std::mem::take(&mut scratch.dd_refine);
        let result = refine_loop(
            RefineSys {
                factor: self,
                dd_basis,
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
            DdBasis::ftran_residual,
            |fac, dr, dx, ws| fac.ftran_sparse(dr, dx, 0.0, ws),
        );
        scratch.dd_refine = dd_ws;
        result
    }

    /// Refines a `BTRAN` solution `y` in place using portable double-double residuals.
    pub(crate) fn refine_btran(
        &self,
        rhs: &Scattered<Position, f64>,
        y: &mut Scattered<LpRow, f64>,
        zero_tol: f64,
        scratch: &mut SolveScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let dd_basis = self.require_dd_basis()?;
        let mut dd_ws = std::mem::take(&mut scratch.dd_refine);
        let result = refine_loop(
            RefineSys {
                factor: self,
                dd_basis,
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
            DdBasis::btran_residual,
            |fac, dr, dy, ws| {
                ws.ensure_dim(fac.dim())?;
                fac.btran_core(dr, dy, 0.0, &mut ws.work, &mut ws.dfs_btran)
            },
        );
        scratch.dd_refine = dd_ws;
        result
    }
}

/// Reusable double-double refinement scratch buffers owned by [`SolveScratch`] (never `Basis`).
#[derive(Clone, Debug)]
pub(super) struct DdRefineScratch {
    vecs: RefineVecs,
    res_row: Scattered<LpRow, f64>,
    res_pos: Scattered<Position, f64>,
    delta_pos: Scattered<Position, f64>,
    delta_row: Scattered<LpRow, f64>,
}

impl Default for DdRefineScratch {
    fn default() -> Self {
        Self {
            vecs: RefineVecs::default(),
            res_row: Scattered::new(0),
            res_pos: Scattered::new(0),
            delta_pos: Scattered::new(0),
            delta_row: Scattered::new(0),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct RefineVecs {
    cur: Vec<Dd>,
    cand: Vec<Dd>,
    res: Vec<Dd>,
    res_cand: Vec<Dd>,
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
