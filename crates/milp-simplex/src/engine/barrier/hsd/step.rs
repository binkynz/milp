//! Mehrotra predictor-corrector step computation with relaxable primal/dual regularization,
//! single-layer outer KKT iterative refinement, and split primal/dual step lengths.

use milp_core::util::{f64_max, f64_min};

use super::space::{HsdPoint, HsdResiduals, assemble_normal_rhs};
use super::step_dir::{
    RefineBuffers, RefineIo, StepDirection, apply_step, build_scaling, compute_dx_component,
    compute_homog_denom, max_step_lengths, projected_mu,
};
use crate::engine::barrier::cholesky::{CholeskySolver, FactorCtx, FactorParams, FactorStatus};
use crate::engine::barrier::standard::{StandardForm, VarKind};
use crate::engine::types::{Error, RunControl};

const MAX_REG_RETRIES: usize = 5;
const MIN_REG: f64 = 1e-11;
const MAX_REG: f64 = 1e-3;
const FRAC_TO_BOUNDARY: f64 = 0.99;

/// Reusable working memory and adaptive regularization state for Mehrotra steps.
#[derive(Clone, Debug)]
pub(in crate::engine::barrier) struct StepState {
    pub(in crate::engine::barrier) reg_p: f64,
    pub(in crate::engine::barrier) reg_d: f64,
    pub(in crate::engine::barrier) diag_d: Vec<f64>,
    /// Dual-eliminated cost term `c - (v / w) * u` for boxed variables.
    pub(in crate::engine::barrier) c_dual_hat: Vec<f64>,
    pub(in crate::engine::barrier) p_rhs: Vec<f64>,
    pub(in crate::engine::barrier) p_vec: Vec<f64>,
    pub(in crate::engine::barrier) d_xp: Vec<f64>,
    pub(in crate::engine::barrier) q_rhs: Vec<f64>,
    pub(in crate::engine::barrier) q_vec: Vec<f64>,
    pub(in crate::engine::barrier) d_xq: Vec<f64>,
    pub(in crate::engine::barrier) r_hat_d: Vec<f64>,
    pub(in crate::engine::barrier) r_xz: Vec<f64>,
    pub(in crate::engine::barrier) r_wv: Vec<f64>,
    pub(in crate::engine::barrier) r_p_scaled: Vec<f64>,
    pub(in crate::engine::barrier) refine: RefineBuffers,
    pub(in crate::engine::barrier) aff: StepDirection,
    pub(in crate::engine::barrier) corr: StepDirection,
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
    pub(in crate::engine::barrier) fn new(std_lp: &StandardForm) -> Self {
        let n = std_lp.col_count();
        let m = std_lp.row_count;
        let nb = std_lp.boxed_count();
        Self {
            reg_p: 1e-10,
            reg_d: 1e-10,
            diag_d: vec![0.0; n],
            c_dual_hat: vec![0.0; n],
            p_rhs: vec![0.0; m],
            p_vec: vec![0.0; m],
            d_xp: vec![0.0; n],
            q_rhs: vec![0.0; m],
            q_vec: vec![0.0; m],
            d_xq: vec![0.0; n],
            r_hat_d: vec![0.0; n],
            r_xz: vec![0.0; n],
            r_wv: vec![0.0; nb],
            r_p_scaled: vec![0.0; m],
            refine: RefineBuffers::new(m),
            aff: StepDirection::new(std_lp),
            corr: StepDirection::new(std_lp),
        }
    }

    /// Computes a full Mehrotra predictor-corrector step and applies split primal/dual step
    /// lengths `(alpha_p, alpha_d)` to `pt`.
    pub(in crate::engine::barrier) fn compute_and_apply(
        &mut self,
        ctx: FactorCtx<'_>,
        solver: &mut CholeskySolver,
        pt: &mut HsdPoint,
        res: &HsdResiduals,
        control: &mut RunControl<'_>,
    ) -> Result<bool, Error> {
        let std_lp = ctx.std_lp;
        let Some(meta) = self.factor_and_homog(ctx, solver, pt, control)? else {
            return Ok(false);
        };

        // 1. Affine-scaling predictor (eta = 1, pure Newton toward zero complementarity).
        for (j, ((&kind, &xj), &zj)) in std_lp.kinds.iter().zip(&pt.x).zip(&pt.z).enumerate() {
            *self.r_xz.get_mut(j).ok_or(Error::DimensionMismatch)? =
                if matches!(kind, VarKind::Free) {
                    0.0
                } else {
                    -xj * zj
                };
        }
        for ((dst, &wk), &vk) in self.r_wv.iter_mut().zip(&pt.w).zip(&pt.v) {
            *dst = -wk * vk;
        }
        let aff_req = StepReq {
            eta: 1.0,
            r_tk: -pt.tau * pt.kappa,
            meta,
            slot: DirectionSlot::Affine,
        };
        if !self.solve_step_direction(ctx, solver, StepPoint { pt, res }, aff_req, control)? {
            return Ok(false);
        }

        let (aff_primal, aff_dual) = max_step_lengths(std_lp, pt, &self.aff, 1.0);
        let mu_aff = projected_mu(std_lp, pt, &self.aff, aff_primal, aff_dual)?;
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
            .iter()
            .zip(pt.x.iter().zip(&pt.z))
            .zip(self.aff.dx.iter().zip(&self.aff.dz))
            .enumerate()
        {
            *self.r_xz.get_mut(j).ok_or(Error::DimensionMismatch)? =
                if matches!(kind, VarKind::Free) {
                    0.0
                } else {
                    target_mu - xj * zj - dxa * dza
                };
        }
        for ((dst, (&wk, &vk)), (&dwa, &dva)) in self
            .r_wv
            .iter_mut()
            .zip(pt.w.iter().zip(&pt.v))
            .zip(self.aff.dw.iter().zip(&self.aff.dv))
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
        let ok =
            self.solve_step_direction(ctx, solver, StepPoint { pt, res }, corr_req, control)?;
        // Apply deferred regularization update only after all solves against the current factor finish.
        self.apply_reg_update(meta.reg_update);
        if !ok {
            return Ok(false);
        }

        let (mut ap, mut ad) = max_step_lengths(std_lp, pt, &self.corr, FRAC_TO_BOUNDARY);
        let aff_min = f64_min(aff_primal, aff_dual);
        let use_affine = f64_min(ap, ad) < 0.25 * aff_min && aff_min > 1e-6;
        let dir = if use_affine {
            let (ap2, ad2) = max_step_lengths(std_lp, pt, &self.aff, FRAC_TO_BOUNDARY);
            ap = ap2;
            ad = ad2;
            &self.aff
        } else {
            &self.corr
        };
        if !ap.is_finite() || !ad.is_finite() || f64_max(ap, ad).total_cmp(&1e-12).is_le() {
            return Ok(false);
        }

        apply_step(std_lp, pt, dir, ap, ad)?;
        Ok(true)
    }

    fn factor_and_homog(
        &mut self,
        ctx: FactorCtx<'_>,
        solver: &mut CholeskySolver,
        pt: &HsdPoint,
        control: &mut RunControl<'_>,
    ) -> Result<Option<FactorMeta>, Error> {
        let std_lp = ctx.std_lp;
        let symbolic = ctx.symbolic;
        let mut factored = false;
        let mut reg_update = RegUpdate::Hold;
        let mut factored_reg_p = self.reg_p;
        let mut factored_reg_d = self.reg_d;

        for _ in 0..MAX_REG_RETRIES {
            factored_reg_p = self.reg_p;
            factored_reg_d = self.reg_d;
            build_scaling(
                std_lp,
                pt,
                factored_reg_p,
                &mut self.diag_d,
                &mut self.c_dual_hat,
            )?;
            let status = solver.factorize(
                ctx,
                FactorParams {
                    diag_d: &self.diag_d,
                    reg_d: factored_reg_d,
                    pivot_floor: factored_reg_d * 1e-3,
                },
                control,
            )?;
            match status {
                FactorStatus::Ok { num_shifts, .. } => {
                    factored = true;
                    reg_update = if num_shifts == 0 {
                        RegUpdate::Relax
                    } else if num_shifts > symbolic.dim / 4 {
                        RegUpdate::Bump
                    } else {
                        RegUpdate::Hold
                    };
                    break;
                }
                FactorStatus::Singular => self.bump_reg(),
            }
        }
        if !factored {
            return Ok(None);
        }

        assemble_normal_rhs(
            std_lp,
            &std_lp.rhs,
            &self.diag_d,
            &self.c_dual_hat,
            &mut self.p_rhs,
        )?;
        self.refine.solve_refined(
            ctx,
            solver,
            (&self.diag_d, factored_reg_d),
            RefineIo {
                rhs: &self.p_rhs,
                sol: &mut self.p_vec,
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
            factored_reg_p,
            factored_reg_d,
        )?;
        if !denom.is_finite() || denom.total_cmp(&0.0).is_le() {
            self.bump_reg();
            return Ok(None);
        }
        Ok(Some(FactorMeta {
            denom,
            reg_d: factored_reg_d,
            reg_update,
        }))
    }

    fn apply_reg_update(&mut self, update: RegUpdate) {
        match update {
            RegUpdate::Hold => {}
            RegUpdate::Relax => {
                self.reg_p = f64_max(MIN_REG, self.reg_p * 0.5);
                self.reg_d = f64_max(MIN_REG, self.reg_d * 0.5);
            }
            RegUpdate::Bump => self.bump_reg(),
        }
    }

    fn bump_reg(&mut self) {
        self.reg_p = f64_min(MAX_REG, self.reg_p * 10.0);
        self.reg_d = f64_min(MAX_REG, self.reg_d * 10.0);
    }

    fn solve_step_direction(
        &mut self,
        ctx: FactorCtx<'_>,
        solver: &mut CholeskySolver,
        point: StepPoint<'_>,
        req: StepReq,
        control: &mut RunControl<'_>,
    ) -> Result<bool, Error> {
        let StepPoint { pt, res } = point;
        let std_lp = ctx.std_lp;
        let StepReq {
            eta,
            r_tk,
            meta,
            slot,
        } = req;
        for (dst, &rp) in self.r_p_scaled.iter_mut().zip(&res.r_p) {
            *dst = eta * rp;
        }
        let mut r_hat_g = eta * res.r_g + r_tk / pt.tau;

        for (j, ((&kind, &rd), (&xj, &rxz))) in std_lp
            .kinds
            .iter()
            .zip(&res.r_d)
            .zip(pt.x.iter().zip(&self.r_xz))
            .enumerate()
        {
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
            *self.r_hat_d.get_mut(j).ok_or(Error::DimensionMismatch)? = val;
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
            solver,
            (&self.diag_d, meta.reg_d),
            RefineIo {
                rhs: &self.q_rhs,
                sol: &mut self.q_vec,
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

        let mut btq = 0.0_f64;
        for (&b, &q) in std_lp.rhs.iter().zip(&self.q_vec) {
            btq += b * q;
        }
        let mut gap_ctdx = 0.0_f64;
        for ((&kind, &cj), &dxq) in std_lp.kinds.iter().zip(&std_lp.costs).zip(&self.d_xq) {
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
            return Ok(false);
        }
        let dkappa = (r_tk - pt.kappa * dtau) / pt.tau;
        if !dkappa.is_finite() {
            return Ok(false);
        }

        let dir = match slot {
            DirectionSlot::Affine => &mut self.aff,
            DirectionSlot::Corrector => &mut self.corr,
        };
        dir.dtau = dtau;
        dir.dkappa = dkappa;
        for ((dst, &q), &p) in dir.dy.iter_mut().zip(&self.q_vec).zip(&self.p_vec) {
            let dyj = q + p * dtau;
            if !dyj.is_finite() {
                return Ok(false);
            }
            *dst = dyj;
        }
        for (j, ((dst, &dxq), &dxp)) in dir
            .dx
            .iter_mut()
            .zip(&self.d_xq)
            .zip(&self.d_xp)
            .enumerate()
        {
            let dxj = dxq + dxp * dtau;
            if !dxj.is_finite() {
                return Ok(false);
            }
            *dst = dxj;
            let kind = *std_lp.kinds.get(j).ok_or(Error::DimensionMismatch)?;
            let dzj = if matches!(kind, VarKind::Free) {
                0.0
            } else {
                let xj = *pt.x.get(j).ok_or(Error::DimensionMismatch)?;
                let zj = *pt.z.get(j).ok_or(Error::DimensionMismatch)?;
                let rxz = *self.r_xz.get(j).ok_or(Error::DimensionMismatch)?;
                (rxz - zj * dxj) / xj
            };
            if !dzj.is_finite() {
                return Ok(false);
            }
            *dir.dz.get_mut(j).ok_or(Error::DimensionMismatch)? = dzj;
        }
        for (k, (&col_idx, &upper)) in std_lp
            .boxed_cols
            .iter()
            .zip(&std_lp.boxed_upper)
            .enumerate()
        {
            let ru = eta * (*res.r_u.get(k).ok_or(Error::DimensionMismatch)?);
            let dxj = *dir.dx.get(col_idx).ok_or(Error::DimensionMismatch)?;
            let wk = *pt.w.get(k).ok_or(Error::DimensionMismatch)?;
            let vk = *pt.v.get(k).ok_or(Error::DimensionMismatch)?;
            let rwv = *self.r_wv.get(k).ok_or(Error::DimensionMismatch)?;
            let dwk = ru + upper * dtau - dxj;
            let dvk = (rwv - vk * dwk) / wk;
            if !dwk.is_finite() || !dvk.is_finite() {
                return Ok(false);
            }
            *dir.dw.get_mut(k).ok_or(Error::DimensionMismatch)? = dwk;
            *dir.dv.get_mut(k).ok_or(Error::DimensionMismatch)? = dvk;
        }
        Ok(true)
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
