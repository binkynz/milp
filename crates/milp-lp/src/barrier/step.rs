//! Mehrotra predictor-corrector step computation with relaxable primal/dual regularization,
//! single-layer outer KKT iterative refinement, and split primal/dual step lengths.

use milp_core::clock::RunControl;
use milp_core::coord::LpRow;
use milp_core::index::{IndexVec, TableKind};
use milp_core::kernel::KernelDispatch;
use milp_core::units::NonNegFiniteF64;
use milp_core::util::{f64_max, f64_min};

use super::space::{HsdPoint, HsdResiduals, assemble_normal_rhs};
use super::step_dir::{
    RefineBuffers, RefineIo, StepDirection, build_scaling, compute_dx_component,
    compute_homog_denom,
};
use crate::barrier::cholesky::{CholeskySolver, FactorCtx, FactoredCholesky};
use crate::barrier::standard::{BoxIdx, StandardForm, StdCol, VarKind};
use crate::error::{Error, Stage};

const MAX_REG_RETRIES: usize = 5;
const MIN_REG: f64 = 1e-11;
const MAX_REG: f64 = 1e-3;
const INIT_REG: f64 = 1e-10;
const FRAC_TO_BOUNDARY: f64 = 0.99;

/// Outcome of computing and applying one Mehrotra predictor-corrector step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepOutcome {
    /// Step succeeded and updated the HSD iterate.
    Applied,
    /// Numerical breakdown prevented completing the step.
    Breakdown,
}

/// Paired primal/dual Tikhonov regularization parameters.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Regularization {
    reg_p: NonNegFiniteF64,
    reg_d: NonNegFiniteF64,
}

impl Regularization {
    #[must_use]
    fn initial() -> Self {
        let init = Self::clamped(INIT_REG);
        Self {
            reg_p: init,
            reg_d: init,
        }
    }

    fn clamped(v: f64) -> NonNegFiniteF64 {
        let bounded = f64_min(MAX_REG, f64_max(MIN_REG, v));
        NonNegFiniteF64::new(bounded).unwrap_or(NonNegFiniteF64::ZERO)
    }

    #[must_use]
    pub(crate) const fn reg_p(self) -> NonNegFiniteF64 {
        self.reg_p
    }

    #[must_use]
    pub(crate) const fn reg_d(self) -> NonNegFiniteF64 {
        self.reg_d
    }

    fn relax(&mut self) {
        self.reg_p = Self::clamped(self.reg_p.get() * 0.5);
        self.reg_d = Self::clamped(self.reg_d.get() * 0.5);
    }

    fn bump(&mut self) {
        self.reg_p = Self::clamped(self.reg_p.get() * 10.0);
        self.reg_d = Self::clamped(self.reg_d.get() * 10.0);
    }

    fn apply_update(&mut self, update: RegUpdate) {
        match update {
            RegUpdate::Hold => {}
            RegUpdate::Relax => self.relax(),
            RegUpdate::Bump => self.bump(),
        }
    }
}

/// Reusable working memory and adaptive regularization state for Mehrotra steps.
#[derive(Clone, Debug)]
pub(crate) struct StepState {
    pub(crate) reg: Regularization,
    pub(crate) diag_d: IndexVec<StdCol, f64>,
    /// Dual-eliminated cost term `c - (v / w) * u` for boxed variables.
    pub(crate) c_dual_hat: IndexVec<StdCol, f64>,
    pub(crate) p_rhs: IndexVec<LpRow, f64>,
    pub(crate) p_vec: IndexVec<LpRow, f64>,
    pub(crate) d_xp: IndexVec<StdCol, f64>,
    pub(crate) q_rhs: IndexVec<LpRow, f64>,
    pub(crate) q_vec: IndexVec<LpRow, f64>,
    pub(crate) d_xq: IndexVec<StdCol, f64>,
    pub(crate) r_hat_d: IndexVec<StdCol, f64>,
    pub(crate) r_xz: IndexVec<StdCol, f64>,
    pub(crate) r_wv: IndexVec<BoxIdx, f64>,
    pub(crate) r_p_scaled: IndexVec<LpRow, f64>,
    pub(crate) refine: RefineBuffers,
    pub(crate) aff: StepDirection,
    pub(crate) corr: StepDirection,
    pub(crate) kd: KernelDispatch,
}

#[derive(Clone, Copy)]
struct StepPoint<'a> {
    pt: &'a HsdPoint,
    res: &'a HsdResiduals,
}

#[derive(Clone, Copy)]
enum RegUpdate {
    Hold,
    Relax,
    Bump,
}

#[derive(Clone, Copy)]
struct FactorMeta {
    denom: f64,
    reg_d: f64,
    reg_update: RegUpdate,
}

impl StepState {
    /// Allocates step scratch buffers with conservative initial regularization.
    #[must_use]
    pub(crate) fn new(std_lp: &StandardForm) -> Self {
        let n = std_lp.col_count();
        let m = std_lp.row_count;
        let nb = std_lp.boxed_count();
        Self {
            reg: Regularization::initial(),
            diag_d: IndexVec::constant(n, 0.0),
            c_dual_hat: IndexVec::constant(n, 0.0),
            p_rhs: IndexVec::constant(m, 0.0),
            p_vec: IndexVec::constant(m, 0.0),
            d_xp: IndexVec::constant(n, 0.0),
            q_rhs: IndexVec::constant(m, 0.0),
            q_vec: IndexVec::constant(m, 0.0),
            d_xq: IndexVec::constant(n, 0.0),
            r_hat_d: IndexVec::constant(n, 0.0),
            r_xz: IndexVec::constant(n, 0.0),
            r_wv: IndexVec::constant(nb, 0.0),
            r_p_scaled: IndexVec::constant(m, 0.0),
            refine: RefineBuffers::new(m),
            aff: StepDirection::new(std_lp),
            corr: StepDirection::new(std_lp),
            kd: KernelDispatch::new(),
        }
    }

    /// Computes a full Mehrotra predictor-corrector step and applies split primal/dual step
    /// lengths `(alpha_p, alpha_d)` to `pt`.
    pub(crate) fn compute_and_apply(
        &mut self,
        ctx: FactorCtx<'_>,
        solver: &mut CholeskySolver,
        pt: &mut HsdPoint,
        res: &HsdResiduals,
        control: &mut RunControl<'_>,
    ) -> Result<StepOutcome, Error> {
        let std_lp = ctx.std_lp;
        let kd = self.kd;
        let Some((mut factored, meta)) = self.factor_and_homog(ctx, solver, pt, control)? else {
            return Ok(StepOutcome::Breakdown);
        };

        // 1. Affine-scaling predictor (eta = 1, pure Newton toward zero complementarity).
        for (j, ((&kind, &xj), &zj)) in std_lp
            .kinds
            .as_slice()
            .iter()
            .zip(pt.x.as_slice())
            .zip(pt.z.as_slice())
            .enumerate()
        {
            let std_col = StdCol::new(TableKind::Columns.check_u32(j)?);
            *self.r_xz.get_mut(std_col).ok_or(Error::DimensionMismatch)? =
                if matches!(kind, VarKind::Free) {
                    0.0
                } else {
                    -xj * zj
                };
        }
        for ((dst, &wk), &vk) in self
            .r_wv
            .as_mut_slice()
            .iter_mut()
            .zip(pt.w.as_slice())
            .zip(pt.v.as_slice())
        {
            *dst = -wk * vk;
        }
        let aff_req = StepReq {
            eta: 1.0,
            r_tk: -pt.tau * pt.kappa,
            meta,
            slot: DirectionSlot::Affine,
        };
        if matches!(
            self.solve_step_direction(ctx, &mut factored, StepPoint { pt, res }, aff_req, control)?,
            StepOutcome::Breakdown
        ) {
            return Ok(StepOutcome::Breakdown);
        }

        let (aff_primal, aff_dual) = pt.max_step_lengths(std_lp, &self.aff, 1.0);
        let mu_aff = pt.projected_mu(std_lp, &self.aff, aff_primal, aff_dual)?;
        let ratio = if res.mu.total_cmp(&0.0).is_gt() {
            f64_min(f64_max(mu_aff / res.mu, 0.0), 1.0)
        } else {
            0.0
        };
        let sigma = f64_min(f64_max(ratio * ratio * ratio, 1e-6), 0.9);
        let target_mu = sigma * res.mu;

        // 2. Mehrotra corrector (eta = 1 - sigma, second-order complementarity correction).
        for (j, ((&kind, (&xj, &zj)), (&dxa, &dza))) in std_lp
            .kinds
            .as_slice()
            .iter()
            .zip(pt.x.as_slice().iter().zip(pt.z.as_slice()))
            .zip(self.aff.dx.as_slice().iter().zip(self.aff.dz.as_slice()))
            .enumerate()
        {
            let std_col = StdCol::new(TableKind::Columns.check_u32(j)?);
            *self.r_xz.get_mut(std_col).ok_or(Error::DimensionMismatch)? =
                if matches!(kind, VarKind::Free) {
                    0.0
                } else {
                    target_mu - xj * zj - dxa * dza
                };
        }
        for ((dst, (&wk, &vk)), (&dwa, &dva)) in self
            .r_wv
            .as_mut_slice()
            .iter_mut()
            .zip(pt.w.as_slice().iter().zip(pt.v.as_slice()))
            .zip(self.aff.dw.as_slice().iter().zip(self.aff.dv.as_slice()))
        {
            *dst = target_mu - wk * vk - dwa * dva;
        }
        let r_tk_corr = target_mu - pt.tau * pt.kappa - self.aff.dtau * self.aff.dkappa;
        let corr_req = StepReq {
            eta: 1.0 - sigma,
            r_tk: r_tk_corr,
            meta,
            slot: DirectionSlot::Corrector,
        };
        let corr_outcome = self.solve_step_direction(
            ctx,
            &mut factored,
            StepPoint { pt, res },
            corr_req,
            control,
        )?;
        // Apply deferred regularization update only after all solves against the current factor finish.
        self.reg.apply_update(meta.reg_update);
        if matches!(corr_outcome, StepOutcome::Breakdown) {
            return Ok(StepOutcome::Breakdown);
        }

        let (mut ap, mut ad) = pt.max_step_lengths(std_lp, &self.corr, FRAC_TO_BOUNDARY);
        let aff_min = f64_min(aff_primal, aff_dual);
        let use_affine = f64_min(ap, ad) < 0.25 * aff_min && aff_min > 1e-6;
        let dir = if use_affine {
            let (ap2, ad2) = pt.max_step_lengths(std_lp, &self.aff, FRAC_TO_BOUNDARY);
            ap = ap2;
            ad = ad2;
            &self.aff
        } else {
            &self.corr
        };
        if !ap.is_finite() || !ad.is_finite() || f64_max(ap, ad).total_cmp(&1e-12).is_le() {
            return Ok(StepOutcome::Breakdown);
        }

        pt.apply_step(std_lp, dir, ap, ad, kd)?;
        Ok(StepOutcome::Applied)
    }

    fn factor_and_homog<'a>(
        &mut self,
        ctx: FactorCtx<'_>,
        solver: &'a mut CholeskySolver,
        pt: &HsdPoint,
        control: &mut RunControl<'_>,
    ) -> Result<Option<(FactoredCholesky<'a>, FactorMeta)>, Error> {
        let std_lp = ctx.std_lp;
        let dim = ctx.symbolic.dim;
        let c_dual_hat = &mut self.c_dual_hat;
        let Some((mut factored, factored_reg)) = solver.factorize_with_retry(
            ctx,
            MAX_REG_RETRIES,
            &mut self.reg,
            |cur| {
                let pivot_floor = NonNegFiniteF64::new(cur.reg_d().get() * 1e-3).map_err(|_| {
                    Error::NumericalFailure {
                        stage: Stage::Barrier,
                    }
                })?;
                Ok((*cur, cur.reg_d(), pivot_floor))
            },
            self.diag_d.as_mut_slice(),
            |cur, diag_slice| build_scaling(std_lp, pt, cur.reg_p().get(), diag_slice, c_dual_hat),
            Regularization::bump,
            control,
        )?
        else {
            return Ok(None);
        };

        let num_shifts = factored.num_shifts();
        let reg_update = if num_shifts == 0 {
            RegUpdate::Relax
        } else if num_shifts > dim / 4 {
            RegUpdate::Bump
        } else {
            RegUpdate::Hold
        };
        let primal_reg = factored_reg.reg_p().get();
        let dual_reg = factored_reg.reg_d().get();

        assemble_normal_rhs(
            std_lp,
            &std_lp.rhs,
            &self.diag_d,
            &self.c_dual_hat,
            &mut self.p_rhs,
        )?;
        self.refine.solve_refined(
            ctx,
            &mut factored,
            (self.diag_d.as_slice(), dual_reg),
            RefineIo {
                rhs: self.p_rhs.as_slice(),
                sol: self.p_vec.as_mut_slice(),
            },
            control,
        )?;
        compute_dx_component(
            std_lp,
            &self.diag_d,
            &self.p_vec,
            &self.c_dual_hat,
            &mut self.d_xp,
        )?;

        let denom = compute_homog_denom(
            std_lp,
            pt,
            &self.p_vec,
            &self.d_xp,
            (primal_reg, dual_reg),
            self.kd,
        )?;
        if !denom.is_finite() || denom.total_cmp(&0.0).is_le() {
            self.reg.bump();
            return Ok(None);
        }
        Ok(Some((
            factored,
            FactorMeta {
                denom,
                reg_d: dual_reg,
                reg_update,
            },
        )))
    }

    fn solve_step_direction(
        &mut self,
        ctx: FactorCtx<'_>,
        factored: &mut FactoredCholesky<'_>,
        point: StepPoint<'_>,
        req: StepReq,
        control: &mut RunControl<'_>,
    ) -> Result<StepOutcome, Error> {
        let StepPoint { pt, res } = point;
        let std_lp = ctx.std_lp;
        let StepReq {
            eta,
            r_tk,
            meta,
            slot,
        } = req;
        if self.r_p_scaled.len() != res.r_p.len() {
            return Err(Error::DimensionMismatch);
        }
        self.r_p_scaled
            .as_mut_slice()
            .copy_from_slice(res.r_p.as_slice());
        self.kd.scale_slice(self.r_p_scaled.as_mut_slice(), eta);
        let mut r_hat_g = eta * res.r_g + r_tk / pt.tau;

        for (j, ((&kind, &rd), (&xj, &rxz))) in std_lp
            .kinds
            .as_slice()
            .iter()
            .zip(res.r_d.as_slice())
            .zip(pt.x.as_slice().iter().zip(self.r_xz.as_slice()))
            .enumerate()
        {
            let std_col = StdCol::new(TableKind::Columns.check_u32(j)?);
            let val = match kind {
                VarKind::Lower => eta * rd - rxz / xj,
                VarKind::Boxed { upper, box_idx } => {
                    let wk = *pt.w.get(box_idx).ok_or(Error::DimensionMismatch)?;
                    let vk = *pt.v.get(box_idx).ok_or(Error::DimensionMismatch)?;
                    let rwv = *self.r_wv.get(box_idx).ok_or(Error::DimensionMismatch)?;
                    let ru = eta * (*res.r_u.get(box_idx).ok_or(Error::DimensionMismatch)?);
                    let upper_term = (rwv - vk * ru) / wk;
                    r_hat_g += upper_term * upper;
                    eta * rd - rxz / xj + upper_term
                }
                VarKind::Free => eta * rd,
            };
            *self
                .r_hat_d
                .get_mut(std_col)
                .ok_or(Error::DimensionMismatch)? = val;
        }

        assemble_normal_rhs(
            std_lp,
            &self.r_p_scaled,
            &self.diag_d,
            &self.r_hat_d,
            &mut self.q_rhs,
        )?;
        self.refine.solve_refined(
            ctx,
            factored,
            (self.diag_d.as_slice(), meta.reg_d),
            RefineIo {
                rhs: self.q_rhs.as_slice(),
                sol: self.q_vec.as_mut_slice(),
            },
            control,
        )?;
        compute_dx_component(
            std_lp,
            &self.diag_d,
            &self.q_vec,
            &self.r_hat_d,
            &mut self.d_xq,
        )?;

        let btq = self
            .kd
            .dot_det(std_lp.rhs.as_slice(), self.q_vec.as_slice());
        let mut gap_ctdx = 0.0_f64;
        for ((&kind, &cj), &dxq) in std_lp
            .kinds
            .as_slice()
            .iter()
            .zip(std_lp.costs.as_slice())
            .zip(self.d_xq.as_slice())
        {
            // Distinct sign from `c_dual_hat = c - (v / w) * u`: the gap equation uses `+ (v / w) * u`.
            let c_gap_hat = match kind {
                VarKind::Boxed { upper, box_idx } => {
                    let wk = *pt.w.get(box_idx).ok_or(Error::DimensionMismatch)?;
                    let vk = *pt.v.get(box_idx).ok_or(Error::DimensionMismatch)?;
                    cj + (vk / wk) * upper
                }
                VarKind::Lower | VarKind::Free => cj,
            };
            gap_ctdx += c_gap_hat * dxq;
        }
        let dtau = (r_hat_g - btq + gap_ctdx) / meta.denom;
        if !dtau.is_finite() {
            return Ok(StepOutcome::Breakdown);
        }
        let dkappa = (r_tk - pt.kappa * dtau) / pt.tau;
        if !dkappa.is_finite() {
            return Ok(StepOutcome::Breakdown);
        }
        self.fill_direction_vectors(std_lp, point, eta, (dtau, dkappa), slot)
    }

    fn fill_direction_vectors(
        &mut self,
        std_lp: &StandardForm,
        point: StepPoint<'_>,
        eta: f64,
        homog: (f64, f64),
        slot: DirectionSlot,
    ) -> Result<StepOutcome, Error> {
        let StepPoint { pt, res } = point;
        let (dtau, dkappa) = homog;

        let dir = match slot {
            DirectionSlot::Affine => &mut self.aff,
            DirectionSlot::Corrector => &mut self.corr,
        };
        dir.dtau = dtau;
        dir.dkappa = dkappa;
        if dir.dy.len() != self.q_vec.len() || dir.dy.len() != self.p_vec.len() {
            return Err(Error::DimensionMismatch);
        }
        dir.dy.as_mut_slice().copy_from_slice(self.q_vec.as_slice());
        self.kd
            .axpy_sub(dir.dy.as_mut_slice(), self.p_vec.as_slice(), -dtau);
        if dir.dy.as_slice().iter().any(|v| !v.is_finite()) {
            return Ok(StepOutcome::Breakdown);
        }

        let kinds = std_lp.kinds.as_slice();
        for (j, ((dst, &dxq), &dxp)) in dir
            .dx
            .as_mut_slice()
            .iter_mut()
            .zip(self.d_xq.as_slice())
            .zip(self.d_xp.as_slice())
            .enumerate()
        {
            let std_col = StdCol::new(TableKind::Columns.check_u32(j)?);
            let dxj = dxq + dxp * dtau;
            if !dxj.is_finite() {
                return Ok(StepOutcome::Breakdown);
            }
            *dst = dxj;
            let kind = *kinds.get(j).ok_or(Error::DimensionMismatch)?;
            let dzj = if matches!(kind, VarKind::Free) {
                0.0
            } else {
                let xj = *pt.x.get(std_col).ok_or(Error::DimensionMismatch)?;
                let zj = *pt.z.get(std_col).ok_or(Error::DimensionMismatch)?;
                let rxz = *self.r_xz.get(std_col).ok_or(Error::DimensionMismatch)?;
                (rxz - zj * dxj) / xj
            };
            if !dzj.is_finite() {
                return Ok(StepOutcome::Breakdown);
            }
            *dir.dz.get_mut(std_col).ok_or(Error::DimensionMismatch)? = dzj;
        }
        for (box_idx, bv) in std_lp.boxed.iter() {
            let ru = eta * (*res.r_u.get(box_idx).ok_or(Error::DimensionMismatch)?);
            let dxj = *dir.dx.get(bv.col).ok_or(Error::DimensionMismatch)?;
            let wk = *pt.w.get(box_idx).ok_or(Error::DimensionMismatch)?;
            let vk = *pt.v.get(box_idx).ok_or(Error::DimensionMismatch)?;
            let rwv = *self.r_wv.get(box_idx).ok_or(Error::DimensionMismatch)?;
            let dwk = ru + bv.upper * dtau - dxj;
            let dvk = (rwv - vk * dwk) / wk;
            if !dwk.is_finite() || !dvk.is_finite() {
                return Ok(StepOutcome::Breakdown);
            }
            *dir.dw.get_mut(box_idx).ok_or(Error::DimensionMismatch)? = dwk;
            *dir.dv.get_mut(box_idx).ok_or(Error::DimensionMismatch)? = dvk;
        }
        Ok(StepOutcome::Applied)
    }
}

#[derive(Clone, Copy)]
struct StepReq {
    eta: f64,
    r_tk: f64,
    meta: FactorMeta,
    slot: DirectionSlot,
}

#[derive(Clone, Copy)]
enum DirectionSlot {
    Affine,
    Corrector,
}
