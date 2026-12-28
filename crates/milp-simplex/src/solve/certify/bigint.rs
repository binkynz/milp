//! Arbitrary-precision Dixon-first basis solve and primal feasibility checks under
//! `feature = "bigint"`.

use core::sync::atomic::{AtomicBool, Ordering};

use milp_core::clock::Ops;
use milp_core::domain::Endpoint;
use milp_core::index::IndexVec;
use milp_core::util::usize_to_u64;
use milp_exact::Rational;
use milp_exact::linear::{self, SquareSystem};
use milp_exact::rational::lcm_denominators;
use milp_exact::value::Value;

use super::basis_solve::{BasisSolve, RawCertPair};
use crate::cert::CertValue;
use crate::counter::{RunControl, StopKind};
use crate::engine::bound::WorkingView;
use crate::engine::state::Partition;
use crate::error::{Error, Stage, TableKind};
use crate::model::Model;
use crate::slot::{ColumnKind, LpCol, classify_col};

fn build_basis_i64_rows(
    model: &Model,
    partition: &Partition,
) -> Result<Vec<Vec<(usize, i64)>>, Error> {
    let dim = model.row_count();
    let var_count = model.var_count();
    let mut rows: Vec<Vec<(usize, i64)>> = vec![Vec::new(); dim];
    for (pos, &col) in partition.basic_cols().iter() {
        match classify_col(var_count, dim, col)? {
            ColumnKind::Structural(lp_col) => {
                if let Some((col_rows, coeffs)) = model.col(lp_col) {
                    for (&r, &v) in col_rows.iter().zip(coeffs) {
                        if v != 0 {
                            let row_vec =
                                rows.get_mut(r.index()).ok_or(Error::DimensionMismatch)?;
                            row_vec.push((pos.index(), v));
                        }
                    }
                }
            }
            ColumnKind::Logical(lp_row) => {
                let row_vec = rows
                    .get_mut(lp_row.index())
                    .ok_or(Error::DimensionMismatch)?;
                row_vec.push((pos.index(), -1));
            }
        }
    }
    Ok(rows)
}

/// Solves `(B x = primal_rhs, B^T y = dual_rhs)` in exact arbitrary precision, returning
/// canonical [`CertValue`] vectors without discarding >384-bit coordinates.
pub(super) fn solve_pair_bigint(
    model: &Model,
    partition: &Partition,
    primal_rhs: &[Value],
    dual_rhs: &[Value],
    control: &mut RunControl<'_>,
) -> Result<BasisSolve<RawCertPair>, Error> {
    let dim = model.row_count();
    let rows = build_basis_i64_rows(model, partition)?;
    let scale_rhs = |values: &[Value], control: &mut RunControl<'_>| {
        if let Some(stop) = control.stop_reason() {
            return Err(stop);
        }
        let _ = control.record_exact_wide_check(Ops::new(usize_to_u64(values.len())));
        let common = lcm_denominators(values);
        if let Some(stop) = control.stop_reason() {
            return Err(stop);
        }
        let mut scaled = Vec::with_capacity(values.len());
        for val in values {
            if let Some(stop) = control.stop_reason() {
                return Err(stop);
            }
            let _ = control.record_exact_wide_check(Ops::new(1));
            scaled.push(val.numerator().to_bigint() * (&common / val.denominator().to_bigint()));
        }
        Ok((scaled, common))
    };
    let (p_int, p_scale) = match scale_rhs(primal_rhs, control) {
        Ok(res) => res,
        Err(stop) => return Ok(BasisSolve::Stopped(stop)),
    };
    let (d_int, d_scale) = match scale_rhs(dual_rhs, control) {
        Ok(res) => res,
        Err(stop) => return Ok(BasisSolve::Stopped(stop)),
    };
    let map_linear_error = |err: linear::Error| match err {
        linear::Error::DuplicateEntry { .. } => Error::DuplicateEntry,
        linear::Error::Empty
        | linear::Error::NotSquare { .. }
        | linear::Error::ConstantCount { .. }
        | linear::Error::ColumnOutOfRange { .. } => Error::DimensionMismatch,
        linear::Error::Singular => Error::SingularBasis { rank: 0, dim },
        linear::Error::LimitReached => Error::CapacityExceeded {
            kind: TableKind::IndexTable,
            count: dim,
            max: u32::MAX,
        },
        linear::Error::Cancelled => Error::NumericalFailure {
            stage: Stage::ConcurrentExec,
        },
        _ => Error::NumericalFailure {
            stage: Stage::LpCertification,
        },
    };
    let system = SquareSystem::<i64>::new(dim, &rows, &p_int).map_err(map_linear_error)?;
    let cancel = AtomicBool::new(control.is_cancelled());
    let mut work_cb = |ops: u64| {
        let _ = control.record_exact_wide_check(Ops::new(ops));
        if control.is_stopped() {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    let options = linear::Options::new()
        .with_cancel(&cancel)
        .with_work_counter(&mut work_cb);
    let solved = match system.solve_pair(&d_int, options) {
        Ok(res) => res,
        Err(linear::Error::Cancelled) => {
            return Ok(BasisSolve::Stopped(
                control.stop_reason().unwrap_or(StopKind::Cancelled),
            ));
        }
        Err(linear::Error::Singular) => return Ok(BasisSolve::Singular),
        Err(linear::Error::LimitReached) => return Ok(BasisSolve::Overflow),
        Err(err) => return Err(map_linear_error(err)),
    };

    let mut primal = Vec::with_capacity(solved.solution.primal.numerators().len());
    let p_denom = solved.solution.primal.denominator() * &p_scale;
    for num in solved.solution.primal.numerators() {
        let rat = Rational::from_bigints(num.clone(), p_denom.clone()).map_err(|_| {
            Error::NumericalFailure {
                stage: Stage::LpCertification,
            }
        })?;
        primal.push(CertValue::from_rational(rat));
    }
    let mut dual = Vec::with_capacity(solved.solution.dual.numerators().len());
    let d_denom = solved.solution.dual.denominator() * &d_scale;
    for num in solved.solution.dual.numerators() {
        let rat = Rational::from_bigints(num.clone(), d_denom.clone()).map_err(|_| {
            Error::NumericalFailure {
                stage: Stage::LpCertification,
            }
        })?;
        dual.push(CertValue::from_rational(rat));
    }
    Ok(BasisSolve::Solved((primal, dual)))
}

pub(super) fn is_primal_feasible_rational(
    view: WorkingView<'_>,
    primal: &IndexVec<LpCol, CertValue>,
) -> Result<bool, Error> {
    let model = view.model();
    for (col, x) in primal.iter() {
        let interval = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let xr = x.to_rational();
        if let Endpoint::Finite(lo) = *interval.lower()
            && xr < Rational::from(lo)
        {
            return Ok(false);
        }
        if let Endpoint::Finite(hi) = *interval.upper()
            && xr > Rational::from(hi)
        {
            return Ok(false);
        }
    }
    for row in model.row_bounds().keys() {
        let interval = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
        let (cols, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
        let mut activity = Rational::ZERO;
        for (&col, &coeff) in cols.iter().zip(coeffs) {
            if coeff == 0 {
                continue;
            }
            let x = primal.get(col).ok_or(Error::DimensionMismatch)?;
            if !x.is_zero() {
                activity += Rational::from(coeff) * x.to_rational();
            }
        }
        if let Endpoint::Finite(lo) = *interval.lower()
            && activity < Rational::from(lo)
        {
            return Ok(false);
        }
        if let Endpoint::Finite(hi) = *interval.upper()
            && activity > Rational::from(hi)
        {
            return Ok(false);
        }
    }
    Ok(true)
}
