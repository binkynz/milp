//! Exact basis-solve certification fallbacks and weak-duality stopped bound verification.

use milp_core::clock::{CounterFamily, Deadline, DetClock, Ops};
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::util::i64_to_f64;
use milp_exact::dyadic::mul_pow2;

use super::certify::nonbasic_exact_value;
use crate::basis::{Partition, Status};
use crate::cert::{
    CertValue, FarkasCertificate, OptimalityCertificate, ReconMode, UnboundedRayCertificate,
    solve_basis_exact, solve_basis_pair, solve_farkas_basis,
};
use crate::lp::{Scaling, WorkingView};
use crate::simplex::EngineState;
use crate::types::{
    Coeff, ColumnKind, Error, LpCol, LpRow, RunControl, RunLimits, StopKind, classify_col,
    structural_col,
};

const MAX_FARKAS_BASIS_CANDIDATES: usize = 8;
const MAX_UNBOUNDED_BASIS_CANDIDATES: usize = 4;

struct BasisRhs {
    primal_rhs: Vec<CertValue>,
    dual_rhs: Vec<CertValue>,
    primal: IndexVec<LpCol, CertValue>,
}

fn assemble_basis_rhs(view: WorkingView<'_>, partition: &Partition) -> Result<BasisRhs, Error> {
    let (var_count, row_count) = (view.model().var_count(), view.model().row_count());
    let mut primal_rhs = vec![CertValue::ZERO; row_count];
    let mut primal = IndexVec::try_constant(var_count, CertValue::ZERO)?;
    for (col, &status) in partition.col_status().iter() {
        if status.is_basic() {
            continue;
        }
        let kind = classify_col(var_count, row_count, col).ok_or(Error::DimensionMismatch)?;
        let bounds = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let x = nonbasic_exact_value(bounds, status);
        if x.is_zero() {
            continue;
        }
        match kind {
            ColumnKind::Structural(lp_col) => {
                *primal.get_mut(lp_col).ok_or(Error::DimensionMismatch)? = x.clone();
                let (rows, coeffs) = view.col_entries(lp_col).ok_or(Error::DimensionMismatch)?;
                for (&row, &coeff) in rows.iter().zip(coeffs) {
                    let delta = CertValue::from_i64(coeff.get())
                        .checked_mul(&x)
                        .ok_or(Error::ExactOverflow)?;
                    let slot = primal_rhs
                        .get_mut(row.index())
                        .ok_or(Error::DimensionMismatch)?;
                    *slot = slot.checked_sub(&delta).ok_or(Error::ExactOverflow)?;
                }
            }
            ColumnKind::Logical(lp_row) => {
                let slot = primal_rhs
                    .get_mut(lp_row.index())
                    .ok_or(Error::DimensionMismatch)?;
                *slot = slot.checked_add(&x).ok_or(Error::ExactOverflow)?;
            }
        }
    }
    let mut dual_rhs = Vec::with_capacity(row_count);
    for (_, &col) in partition.basic_cols().iter() {
        let c = view.min_col_obj(col).ok_or(Error::DimensionMismatch)?;
        dual_rhs.push(CertValue::from_i64(c.get()));
    }
    Ok(BasisRhs {
        primal_rhs,
        dual_rhs,
        primal,
    })
}

pub(super) fn solve_basis_optimal(
    view: WorkingView<'_>,
    partition: &Partition,
    control: &mut RunControl<'_>,
) -> Result<Option<OptimalityCertificate>, Error> {
    let (var_count, row_count) = (view.model().var_count(), view.model().row_count());
    let BasisRhs {
        primal_rhs,
        dual_rhs,
        mut primal,
    } = assemble_basis_rhs(view, partition)?;
    let (x_b, y_vec) = solve_basis_pair(
        view,
        partition.basic_cols().as_slice(),
        &primal_rhs,
        &dual_rhs,
        control,
    )?;
    for ((_, &col), val) in partition.basic_cols().iter().zip(x_b) {
        if let Some(ColumnKind::Structural(lp_col)) = classify_col(var_count, row_count, col) {
            *primal.get_mut(lp_col).ok_or(Error::DimensionMismatch)? = val;
        }
    }
    let dual = IndexVec::try_from_iter(y_vec)?;
    match OptimalityCertificate::verify(view, primal, dual) {
        Ok(cert) => Ok(Some(cert)),
        Err(Error::InvalidCertificate(_)) => Ok(None),
        Err(err) => Err(err),
    }
}

pub(super) fn solve_basis_farkas(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
    control: &mut RunControl<'_>,
) -> Result<Option<FarkasCertificate>, Error> {
    let (var_count, row_count) = (view.model().var_count(), view.model().row_count());
    let partition = state.basis.partition();
    let mut cands = Vec::new();
    for (pos, &col) in partition.basic_cols().iter() {
        let Some(&scaled_x) = state.iterate.primal.get(col) else {
            continue;
        };
        let x = match classify_col(var_count, row_count, col) {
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
                cands.push((viol, pos, -1_i64));
            }
        }
        if let Endpoint::Finite(hi) = *bounds.upper() {
            let viol = x - i64_to_f64(hi.get());
            if viol.total_cmp(&0.0).is_gt() {
                cands.push((viol, pos, 1_i64));
            }
        }
    }
    cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, pos, sign) in cands.into_iter().take(MAX_FARKAS_BASIS_CANDIDATES) {
        let mut rhs = vec![CertValue::ZERO; row_count];
        *rhs.get_mut(pos.index()).ok_or(Error::DimensionMismatch)? = CertValue::from_i64(sign);
        let ray = solve_farkas_basis(view, partition.basic_cols().as_slice(), &rhs, control)?;
        match FarkasCertificate::verify(view, ray) {
            Ok(cert) => return Ok(Some(cert)),
            Err(Error::InvalidCertificate(_)) => {}
            Err(err) => return Err(err),
        }
    }
    Ok(None)
}

pub(super) fn solve_basis_unbounded(
    view: WorkingView<'_>,
    partition: &Partition,
    ray_hint: Option<&[(LpCol, f64)]>,
    control: &mut RunControl<'_>,
) -> Result<Option<UnboundedRayCertificate>, Error> {
    let (var_count, row_count) = (view.model().var_count(), view.model().row_count());
    let BasisRhs {
        primal_rhs,
        dual_rhs: _,
        primal: mut base_point,
    } = assemble_basis_rhs(view, partition)?;
    let x_b = solve_basis_exact(
        view,
        partition.basic_cols().as_slice(),
        &primal_rhs,
        control,
    )?;
    for ((_, &col), val) in partition.basic_cols().iter().zip(x_b) {
        if let Some(ColumnKind::Structural(lp_col)) = classify_col(var_count, row_count, col) {
            *base_point.get_mut(lp_col).ok_or(Error::DimensionMismatch)? = val;
        }
    }

    let mut entering = Vec::new();
    if let Some(hint) = ray_hint {
        for &(lp_col, val) in hint {
            let col = structural_col(lp_col);
            if partition.status(col).is_some_and(Status::is_nonbasic) && val != 0.0 {
                let sign = if val.total_cmp(&0.0).is_gt() {
                    1_i64
                } else {
                    -1_i64
                };
                entering.push((val.abs(), lp_col, sign));
            }
        }
    }
    entering.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, enter_col, sign) in entering.into_iter().take(MAX_UNBOUNDED_BASIS_CANDIDATES) {
        let mut rhs = vec![CertValue::ZERO; row_count];
        let (rows, coeffs) = view
            .col_entries(enter_col)
            .ok_or(Error::DimensionMismatch)?;
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            let slot = rhs.get_mut(row.index()).ok_or(Error::DimensionMismatch)?;
            // `Coeff` excludes `i64::MIN`, so negation cannot overflow.
            let signed = if sign > 0 { -coeff.get() } else { coeff.get() };
            *slot = CertValue::from_i64(signed);
        }
        let d_b = solve_basis_exact(view, partition.basic_cols().as_slice(), &rhs, control)?;
        let mut ray = Vec::with_capacity(d_b.len().saturating_add(1));
        ray.push((enter_col, CertValue::from_i64(sign)));
        for ((_, &col), val) in partition.basic_cols().iter().zip(d_b) {
            if !val.is_zero()
                && let Some(ColumnKind::Structural(lp_col)) =
                    classify_col(var_count, row_count, col)
            {
                ray.push((lp_col, val));
            }
        }
        ray.sort_unstable_by_key(|&(col, _)| col);
        match UnboundedRayCertificate::verify(view, base_point.clone(), ray) {
            Ok(cert) => return Ok(Some(cert)),
            Err(Error::InvalidCertificate(_)) => {}
            Err(err) => return Err(err),
        }
    }
    if let Some(cert) = probe_logical_unbounded(view, partition, &base_point, control)? {
        return Ok(Some(cert));
    }
    Ok(None)
}

fn probe_logical_unbounded(
    view: WorkingView<'_>,
    partition: &Partition,
    base_point: &IndexVec<LpCol, CertValue>,
    control: &mut RunControl<'_>,
) -> Result<Option<UnboundedRayCertificate>, Error> {
    let (var_count, row_count) = (view.model().var_count(), view.model().row_count());
    let mut probes = Vec::new();
    for row in view.model().all_row_bounds().keys() {
        let log_col = crate::types::logical_col(var_count, row)?;
        let Some(status) = partition.status(log_col) else {
            continue;
        };
        let bounds = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
        let signs: &[i64] = match (status, *bounds.lower(), *bounds.upper()) {
            (Status::AtLower, _, Endpoint::Unbounded) => &[1],
            (Status::AtUpper, Endpoint::Unbounded, _) => &[-1],
            (Status::Free, Endpoint::Unbounded, Endpoint::Unbounded) => &[1, -1],
            (
                Status::Basic(_)
                | Status::AtLower
                | Status::AtUpper
                | Status::Fixed
                | Status::Free
                | Status::SuperBasic,
                _,
                _,
            ) => continue,
        };
        for &sign in signs {
            probes.push((row, sign));
        }
    }
    for (row, sign) in probes.into_iter().take(MAX_UNBOUNDED_BASIS_CANDIDATES) {
        let mut rhs = vec![CertValue::ZERO; row_count];
        *rhs.get_mut(row.index()).ok_or(Error::DimensionMismatch)? = CertValue::from_i64(sign);
        let d_b = solve_basis_exact(view, partition.basic_cols().as_slice(), &rhs, control)?;
        let mut ray = Vec::with_capacity(d_b.len());
        for ((_, &col), val) in partition.basic_cols().iter().zip(d_b) {
            if !val.is_zero()
                && let Some(ColumnKind::Structural(lp_col)) =
                    classify_col(var_count, row_count, col)
            {
                ray.push((lp_col, val));
            }
        }
        if ray.is_empty() {
            continue;
        }
        ray.sort_unstable_by_key(|&(col, _)| col);
        match UnboundedRayCertificate::verify(view, base_point.clone(), ray) {
            Ok(cert) => return Ok(Some(cert)),
            Err(Error::InvalidCertificate(_)) => {}
            Err(err) => return Err(err),
        }
    }
    Ok(None)
}

pub(super) fn try_exact_dual_bound(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
    control: &mut RunControl<'_>,
) -> Result<Option<CertValue>, Error> {
    if view.model().row_count() == 0 {
        return Ok(None);
    }
    if let Some(d_f64) = super::certify::unscale_dual_vec(view, scaling, state)
        && let Some(dual) = super::certify::reconstruct_vec(&d_f64, ReconMode::Rational)
        && let Some(bound) = exact_valid_dual_bound(view, &dual)?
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
    let rhs = match assemble_basis_rhs(view, state.basis.partition()) {
        Ok(rhs) => rhs,
        Err(Error::ExactOverflow) => return Ok(None),
        Err(err) => return Err(err),
    };
    let weights = control.clock().weights();
    let now = control.clock().now();
    let mut sub_clock = match control.clock().cancel_token() {
        Some(tok) => DetClock::with_cancel(control.clock().worker(), weights, tok.clone()),
        None => DetClock::new(control.clock().worker(), weights),
    };
    let mut sub_limits = RunLimits::unbounded();
    if let Some(rem) = control.limits().budget_deadline().remaining(now) {
        sub_limits =
            sub_limits.with_budget_deadline(Deadline::at(sub_clock.now().saturating_add(rem)));
    }
    if let Some(rem) = control.limits().stop_deadline().remaining(now) {
        sub_limits =
            sub_limits.with_stop_deadline(Deadline::at(sub_clock.now().saturating_add(rem)));
    }
    let mut sub_ctrl = RunControl::new(&mut sub_clock, sub_limits);
    let sparse_y = solve_farkas_basis(
        view,
        state.basis.partition().basic_cols().as_slice(),
        &rhs.dual_rhs,
        &mut sub_ctrl,
    );
    let sub_tallies = sub_ctrl.into_tallies();
    control.tallies_mut().exact_solves = control
        .tallies()
        .exact_solves
        .saturating_add(sub_tallies.exact_solves);
    if !sub_tallies.work.is_zero() {
        let rate = u64::from(weights.rate(CounterFamily::Factorisation));
        let ops = if rate == 0 {
            sub_tallies.work.get()
        } else {
            sub_tallies.work.get().div_ceil(rate)
        };
        let _ = control.record(CounterFamily::Factorisation, Ops::new(ops));
    }
    let sparse_y = match sparse_y {
        Ok(y) => y,
        Err(
            Error::SingularBasis
            | Error::ExactOverflow
            | Error::LimitReached
            | Error::NumericalFailure { .. },
        ) => return Ok(None),
        Err(err) => return Err(err),
    };
    let mut dual = IndexVec::try_constant(view.model().row_count(), CertValue::ZERO)?;
    for (row, val) in sparse_y {
        *dual.get_mut(row).ok_or(Error::DimensionMismatch)? = val;
    }
    exact_valid_dual_bound(view, &dual)
}

fn exact_valid_dual_bound(
    view: WorkingView<'_>,
    dual: &IndexVec<LpRow, CertValue>,
) -> Result<Option<CertValue>, Error> {
    if dual.len() != view.model().row_count() {
        return Ok(None);
    }
    let mut dual_obj_min = CertValue::from_i64(view.min_obj_offset().get());
    for (row, y) in dual.iter() {
        let Some(term) = dual_bound_term(y, &view.row_bounds(row).ok_or(Error::DimensionMismatch)?)
        else {
            return Ok(None);
        };
        let Some(next) = dual_obj_min.checked_add(&term) else {
            return Ok(None);
        };
        dual_obj_min = next;
    }
    for col in view.model().all_var_bounds().keys() {
        let c = view.min_var_obj(col).ok_or(Error::DimensionMismatch)?;
        let mut rc = CertValue::from_i64(c.get());
        let (rows, coeffs) = view.col_entries(col).ok_or(Error::DimensionMismatch)?;
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            if coeff.is_zero() {
                continue;
            }
            let y = dual.get(row).ok_or(Error::DimensionMismatch)?;
            let Some(prod) = CertValue::from_i64(coeff.get()).checked_mul(y) else {
                return Ok(None);
            };
            let Some(next) = rc.checked_sub(&prod) else {
                return Ok(None);
            };
            rc = next;
        }
        let Some(term) =
            dual_bound_term(&rc, &view.var_bounds(col).ok_or(Error::DimensionMismatch)?)
        else {
            return Ok(None);
        };
        let Some(next) = dual_obj_min.checked_add(&term) else {
            return Ok(None);
        };
        dual_obj_min = next;
    }
    Ok(match view.sense() {
        ObjSense::Minimize => Some(dual_obj_min),
        ObjSense::Maximize => dual_obj_min.checked_neg(),
    })
}

fn dual_bound_term(mult: &CertValue, iv: &Interval<Coeff>) -> Option<CertValue> {
    if mult.is_zero() {
        return Some(CertValue::ZERO);
    }
    let endpoint = if mult.is_positive() {
        iv.lower().as_finite()
    } else {
        iv.upper().as_finite()
    }?;
    mult.checked_mul(&CertValue::from_i64(endpoint.get()))
}
