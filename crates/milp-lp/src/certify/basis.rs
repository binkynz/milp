//! Exact basis-solve certification fallbacks, rational/dyadic reconstruction helpers, and
//! weak-duality stopped bound verification.

use milp_core::clock::{RunControl, StopKind};
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Endpoint, Sign};
use milp_core::index::IndexVec;
use milp_core::units::FiniteF64;
use milp_core::util::i64_to_f64;
use milp_exact::dyadic::mul_pow2;

use crate::basis::{NonbasicStatus, Partition, Status};
use crate::cert::{
    BasisMatrix, CertValue, DualFarkasCertificate, FarkasCertificate, OptimalityCertificate,
    ReconMode, UnboundedRayCertificate, Verifier,
};
use crate::error::Error;
use crate::lp::{Col, ColumnKind, Position, Scaling, WorkingView};

const MAX_FARKAS_BASIS_CANDIDATES: usize = 8;
const MAX_UNBOUNDED_BASIS_CANDIDATES: usize = 4;

/// Borrowed simplex partition and scaled iterate vectors consumed by exact certification.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CertInput<'a> {
    /// Active basis partition.
    pub(crate) partition: &'a Partition,
    /// Scaled primal iterate indexed by extended [`Col`].
    pub(crate) primal: &'a IndexVec<Col, f64>,
    /// Scaled minimization-oriented dual multipliers indexed by [`LpRow`].
    pub(crate) dual: &'a IndexVec<LpRow, f64>,
}

pub(crate) struct BasisRhs {
    primal_rhs: IndexVec<LpRow, CertValue>,
    dual_rhs: IndexVec<Position, CertValue>,
    primal: IndexVec<LpCol, CertValue>,
}

impl BasisRhs {
    fn assemble(view: WorkingView<'_>, partition: &Partition) -> Result<Self, Error> {
        let (var_count, row_count) = (view.model().var_count(), view.model().row_count());
        let mut primal_rhs = IndexVec::try_constant(row_count, CertValue::ZERO)?;
        let mut primal = IndexVec::try_constant(var_count, CertValue::ZERO)?;
        for (col, &status) in partition.col_status().iter() {
            let Status::Nonbasic(nb) = status else {
                continue;
            };
            let kind = col
                .classify(var_count, row_count)
                .ok_or(Error::DimensionMismatch)?;
            let bounds = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let x = CertValue::from_i64(nb.resting_endpoint(bounds, Coeff::ZERO)?.get());
            if x.is_zero() {
                continue;
            }
            match kind {
                ColumnKind::Structural(lp_col) => {
                    *primal.get_mut(lp_col).ok_or(Error::DimensionMismatch)? = x.clone();
                    let (rows, coeffs) =
                        view.col_entries(lp_col).ok_or(Error::DimensionMismatch)?;
                    for (&row, &coeff) in rows.iter().zip(coeffs) {
                        let delta = CertValue::from_i64(coeff.get())
                            .checked_mul(&x)
                            .ok_or(Error::ExactOverflow)?;
                        let slot = primal_rhs.get_mut(row).ok_or(Error::DimensionMismatch)?;
                        *slot = slot.checked_sub(&delta).ok_or(Error::ExactOverflow)?;
                    }
                }
                ColumnKind::Logical(lp_row) => {
                    let slot = primal_rhs.get_mut(lp_row).ok_or(Error::DimensionMismatch)?;
                    *slot = slot.checked_add(&x).ok_or(Error::ExactOverflow)?;
                }
            }
        }
        let mut dual_rhs = IndexVec::with_capacity(row_count);
        for (_, &col) in partition.basic_cols().iter() {
            let c = view.min_col_obj(col).ok_or(Error::DimensionMismatch)?;
            let _ = dual_rhs.push(CertValue::from_i64(c.get()))?;
        }
        Ok(Self {
            primal_rhs,
            dual_rhs,
            primal,
        })
    }

    pub(super) fn solve_optimal(
        view: WorkingView<'_>,
        partition: &Partition,
        control: &mut RunControl<'_>,
    ) -> Result<Option<OptimalityCertificate>, Error> {
        let (var_count, row_count) = (view.model().var_count(), view.model().row_count());
        let Self {
            primal_rhs,
            dual_rhs,
            mut primal,
        } = Self::assemble(view, partition)?;
        let (x_b, dual) = BasisMatrix::extract(view, partition.basic_cols().as_slice())?
            .solve_pair(&primal_rhs, &dual_rhs, control)?;
        for ((_, &col), (_, val)) in partition.basic_cols().iter().zip(x_b.iter()) {
            if let Some(ColumnKind::Structural(lp_col)) = col.classify(var_count, row_count) {
                *primal.get_mut(lp_col).ok_or(Error::DimensionMismatch)? = val.clone();
            }
        }
        match OptimalityCertificate::verify_view(view, primal, dual) {
            Ok(cert) => Ok(Some(cert)),
            Err(Error::InvalidCertificate(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }

    pub(super) fn solve_farkas(
        view: WorkingView<'_>,
        scaling: &Scaling,
        input: CertInput<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<Option<FarkasCertificate>, Error> {
        let (var_count, row_count) = (view.model().var_count(), view.model().row_count());
        let partition = input.partition;
        let mut cands = Vec::new();
        for (pos, &col) in partition.basic_cols().iter() {
            let Some(&scaled_x) = input.primal.get(col) else {
                continue;
            };
            let x = match col.classify(var_count, row_count) {
                Some(ColumnKind::Structural(c)) => scaling.unscale_primal(c, scaled_x),
                Some(ColumnKind::Logical(r)) => scaling
                    .row_exp(r)
                    .map(|e| mul_pow2(scaled_x, -i32::from(e))),
                None => None,
            };
            let Some(x) = x.filter(|v| v.is_finite()) else {
                continue;
            };
            let Some(bounds) = view.col_bounds(col) else {
                continue;
            };
            if let Endpoint::Finite(lo) = *bounds.lower() {
                let viol = i64_to_f64(lo.get()) - x;
                if viol.total_cmp(&0.0).is_gt() {
                    cands.push((viol, pos, Sign::Neg));
                }
            }
            if let Endpoint::Finite(hi) = *bounds.upper() {
                let viol = x - i64_to_f64(hi.get());
                if viol.total_cmp(&0.0).is_gt() {
                    cands.push((viol, pos, Sign::Pos));
                }
            }
        }
        cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mat = BasisMatrix::extract(view, partition.basic_cols().as_slice())?;
        for (_, pos, sign) in cands.into_iter().take(MAX_FARKAS_BASIS_CANDIDATES) {
            let mut rhs: IndexVec<Position, CertValue> =
                IndexVec::try_constant(row_count, CertValue::ZERO)?;
            *rhs.get_mut(pos).ok_or(Error::DimensionMismatch)? = CertValue::from_i64(sign.as_i64());
            let ray = mat.solve_farkas(&rhs, control)?;
            match FarkasCertificate::verify_view(view, ray) {
                Ok(cert) => return Ok(Some(cert)),
                Err(Error::InvalidCertificate(_)) => {}
                Err(err) => return Err(err),
            }
        }
        Ok(None)
    }

    fn solve_structural_ray(
        view: WorkingView<'_>,
        partition: &Partition,
        mat: &BasisMatrix,
        enter_col: LpCol,
        sign: Sign,
        control: &mut RunControl<'_>,
    ) -> Result<Vec<(LpCol, CertValue)>, Error> {
        let (var_count, row_count) = (view.model().var_count(), view.model().row_count());
        let mut rhs: IndexVec<LpRow, CertValue> =
            IndexVec::try_constant(row_count, CertValue::ZERO)?;
        let (rows, coeffs) = view
            .col_entries(enter_col)
            .ok_or(Error::DimensionMismatch)?;
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            let slot = rhs.get_mut(row).ok_or(Error::DimensionMismatch)?;
            // `Coeff` excludes `i64::MIN`, so negation cannot overflow.
            let signed = if sign.is_pos() {
                -coeff.get()
            } else {
                coeff.get()
            };
            *slot = CertValue::from_i64(signed);
        }
        let d_b = mat.solve_primal(&rhs, control)?;
        let mut ray = Vec::with_capacity(d_b.len().saturating_add(1));
        ray.push((enter_col, CertValue::from_i64(sign.as_i64())));
        for ((_, &col), (_, val)) in partition.basic_cols().iter().zip(d_b.iter()) {
            if !val.is_zero()
                && let Some(ColumnKind::Structural(lp_col)) = col.classify(var_count, row_count)
            {
                ray.push((lp_col, val.clone()));
            }
        }
        ray.sort_unstable_by_key(|&(col, _)| col);
        Ok(ray)
    }

    fn solve_logical_ray(
        view: WorkingView<'_>,
        partition: &Partition,
        mat: &BasisMatrix,
        row: LpRow,
        sign: Sign,
        control: &mut RunControl<'_>,
    ) -> Result<Vec<(LpCol, CertValue)>, Error> {
        let (var_count, row_count) = (view.model().var_count(), view.model().row_count());
        let mut rhs: IndexVec<LpRow, CertValue> =
            IndexVec::try_constant(row_count, CertValue::ZERO)?;
        *rhs.get_mut(row).ok_or(Error::DimensionMismatch)? = CertValue::from_i64(sign.as_i64());
        let d_b = mat.solve_primal(&rhs, control)?;
        let mut ray = Vec::with_capacity(d_b.len());
        for ((_, &col), (_, val)) in partition.basic_cols().iter().zip(d_b.iter()) {
            if !val.is_zero()
                && let Some(ColumnKind::Structural(lp_col)) = col.classify(var_count, row_count)
            {
                ray.push((lp_col, val.clone()));
            }
        }
        ray.sort_unstable_by_key(|&(col, _)| col);
        Ok(ray)
    }

    fn collect_entering_candidates(
        partition: &Partition,
        ray_hint: Option<&[(LpCol, FiniteF64)]>,
    ) -> Vec<(f64, LpCol, Sign)> {
        let mut entering = Vec::new();
        if let Some(hint) = ray_hint {
            for &(lp_col, val) in hint {
                let v = val.get();
                let col = Col::structural(lp_col);
                if partition.status(col).is_some_and(Status::is_nonbasic) && v != 0.0 {
                    let sign = Sign::from_bool(v.total_cmp(&0.0).is_gt());
                    entering.push((v.abs(), lp_col, sign));
                }
            }
        }
        entering.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        entering
    }

    fn collect_logical_probes(
        view: WorkingView<'_>,
        partition: &Partition,
    ) -> Result<Vec<(LpRow, Sign)>, Error> {
        let var_count = view.model().var_count();
        let mut probes = Vec::new();
        for row in view.model().all_row_bounds().keys() {
            let log_col = Col::logical(var_count, row)?;
            let Some(status) = partition.status(log_col) else {
                continue;
            };
            let bounds = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
            let signs: &[Sign] = match (status, *bounds.lower(), *bounds.upper()) {
                (Status::Nonbasic(NonbasicStatus::AtLower), _, Endpoint::Unbounded) => &[Sign::Pos],
                (Status::Nonbasic(NonbasicStatus::AtUpper), Endpoint::Unbounded, _) => &[Sign::Neg],
                (
                    Status::Nonbasic(NonbasicStatus::Free),
                    Endpoint::Unbounded,
                    Endpoint::Unbounded,
                ) => &[Sign::Pos, Sign::Neg],
                (
                    Status::Basic(_)
                    | Status::Nonbasic(
                        NonbasicStatus::AtLower
                        | NonbasicStatus::AtUpper
                        | NonbasicStatus::Fixed
                        | NonbasicStatus::Free
                        | NonbasicStatus::SuperBasic,
                    ),
                    _,
                    _,
                ) => continue,
            };
            for &sign in signs {
                probes.push((row, sign));
            }
        }
        Ok(probes)
    }

    pub(crate) fn solve_unbounded(
        view: WorkingView<'_>,
        partition: &Partition,
        ray_hint: Option<&[(LpCol, FiniteF64)]>,
        control: &mut RunControl<'_>,
    ) -> Result<Option<UnboundedRayCertificate>, Error> {
        let (var_count, row_count) = (view.model().var_count(), view.model().row_count());
        let Self {
            primal_rhs,
            dual_rhs: _,
            primal: mut base_point,
        } = Self::assemble(view, partition)?;
        let mat = BasisMatrix::extract(view, partition.basic_cols().as_slice())?;
        let x_b = mat.solve_primal(&primal_rhs, control)?;
        for ((_, &col), (_, val)) in partition.basic_cols().iter().zip(x_b.iter()) {
            if let Some(ColumnKind::Structural(lp_col)) = col.classify(var_count, row_count) {
                *base_point.get_mut(lp_col).ok_or(Error::DimensionMismatch)? = val.clone();
            }
        }

        for (_, enter_col, sign) in Self::collect_entering_candidates(partition, ray_hint)
            .into_iter()
            .take(MAX_UNBOUNDED_BASIS_CANDIDATES)
        {
            let ray = Self::solve_structural_ray(view, partition, &mat, enter_col, sign, control)?;
            match UnboundedRayCertificate::verify_view(view, base_point.clone(), ray) {
                Ok(cert) => return Ok(Some(cert)),
                Err(Error::InvalidCertificate(_)) => {}
                Err(err) => return Err(err),
            }
        }
        for (row, sign) in Self::collect_logical_probes(view, partition)?
            .into_iter()
            .take(MAX_UNBOUNDED_BASIS_CANDIDATES)
        {
            let ray = Self::solve_logical_ray(view, partition, &mat, row, sign, control)?;
            if ray.is_empty() {
                continue;
            }
            match UnboundedRayCertificate::verify_view(view, base_point.clone(), ray) {
                Ok(cert) => return Ok(Some(cert)),
                Err(Error::InvalidCertificate(_)) => {}
                Err(err) => return Err(err),
            }
        }
        Ok(None)
    }

    pub(super) fn solve_dual_farkas(
        view: WorkingView<'_>,
        partition: &Partition,
        ray_hint: Option<&[(LpCol, FiniteF64)]>,
        control: &mut RunControl<'_>,
    ) -> Result<Option<DualFarkasCertificate>, Error> {
        let mat = BasisMatrix::extract(view, partition.basic_cols().as_slice())?;
        for (_, enter_col, sign) in Self::collect_entering_candidates(partition, ray_hint)
            .into_iter()
            .take(MAX_UNBOUNDED_BASIS_CANDIDATES)
        {
            let ray = Self::solve_structural_ray(view, partition, &mat, enter_col, sign, control)?;
            match DualFarkasCertificate::verify_view(view, ray) {
                Ok(cert) => return Ok(Some(cert)),
                Err(Error::InvalidCertificate(_)) => {}
                Err(err) => return Err(err),
            }
        }
        for (row, sign) in Self::collect_logical_probes(view, partition)?
            .into_iter()
            .take(MAX_UNBOUNDED_BASIS_CANDIDATES)
        {
            let ray = Self::solve_logical_ray(view, partition, &mat, row, sign, control)?;
            if ray.is_empty() {
                continue;
            }
            match DualFarkasCertificate::verify_view(view, ray) {
                Ok(cert) => return Ok(Some(cert)),
                Err(Error::InvalidCertificate(_)) => {}
                Err(err) => return Err(err),
            }
        }
        Ok(None)
    }

    pub(crate) fn try_exact_dual_bound(
        view: WorkingView<'_>,
        scaling: &Scaling,
        input: CertInput<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<Option<CertValue>, Error> {
        if view.model().row_count() == 0 {
            return Ok(None);
        }
        if let Some(d_f64) = scaling.unscale_dual_vec(input.dual)
            && let Some(dual) = ReconMode::Rational.reconstruct_vec(&d_f64)
            && let Some(bound) = Verifier::new(view).dual_bound(&dual)?
        {
            return Ok(Some(bound));
        }
        // Only invoke the exact `B^T y = c_B` fallback when neither cancelled nor past a work limit.
        if !matches!(
            control.stop_reason(),
            None | Some(StopKind::IterLimit | StopKind::Cutoff)
        ) {
            return Ok(None);
        }
        let rhs = match Self::assemble(view, input.partition) {
            Ok(rhs) => rhs,
            Err(Error::ExactOverflow | Error::InvalidBound(_)) => return Ok(None),
            Err(err) => return Err(err),
        };
        let sparse_y = control.with_unbounded_iters(|sub_ctrl| {
            BasisMatrix::extract(view, input.partition.basic_cols().as_slice())?
                .solve_farkas(&rhs.dual_rhs, sub_ctrl)
        });
        let sparse_y = match sparse_y {
            Ok(y) => y,
            Err(
                Error::SingularBasis
                | Error::ExactOverflow
                | Error::LimitReached(_)
                | Error::NumericalFailure { .. },
            ) => return Ok(None),
            Err(err) => return Err(err),
        };
        let mut dual = IndexVec::try_constant(view.model().row_count(), CertValue::ZERO)?;
        for (row, val) in sparse_y {
            *dual.get_mut(row).ok_or(Error::DimensionMismatch)? = val;
        }
        Verifier::new(view).dual_bound(&dual)
    }
}
