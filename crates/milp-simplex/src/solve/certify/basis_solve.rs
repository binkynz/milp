//! Unified exact basis linear-system solver shared across optimality, base-point,
//! Farkas, and recession-ray certification.

use milp_core::index::IndexVec;
use milp_core::util::i64_to_f64;
use milp_exact::elim;
use milp_exact::value::Value;

use super::basis_matrix::{
    BasisMatrix, ElimFailure, assemble_primal, build_dual_rhs, build_primal_rhs,
    classify_elim_error,
};
#[cfg(feature = "bigint")]
use super::bigint;
use super::recon::{ReconMode, ZERO_SNAP_TOL, reconstruct_primal};
use crate::cert::CertValue;
use crate::counter::{RunControl, StopKind};
use crate::engine::bound::WorkingView;
use crate::engine::scale::Scaling;
use crate::engine::state::{Iterate, Partition};
use crate::error::{Error, TableKind};
use crate::slot::{self, ColumnKind, LpCol, LpRow, classify_col};

/// Pair of raw basis-ordered exact primal and dual solution vectors.
pub(super) type RawCertPair = (Vec<CertValue>, Vec<CertValue>);
/// Pair of exact primal column values and exact dual row values.
pub(super) type BasisPair = (IndexVec<LpCol, CertValue>, IndexVec<LpRow, CertValue>);

/// Result of solving one or both exact basis linear systems.
pub(super) enum BasisSolve<T> {
    Solved(T),
    Singular,
    Overflow,
    Stopped(StopKind),
}

/// Which half of `(B x = p, B^T y = d)` a single-system solve needs.
#[derive(Clone, Copy, Debug)]
enum SystemHalf {
    Primal,
    Dual,
}

#[derive(Clone, Copy)]
struct RhsPair<'a> {
    primal: &'a [Value],
    dual: &'a [Value],
}

/// Shared exact basis solver trying 384-bit sparse elimination first and escalating
/// overflow once to optional `bigint` modular solving without losing >384-bit values.
pub(super) struct BasisSolver<'a> {
    view: WorkingView<'a>,
    partition: &'a Partition,
}

impl<'a> BasisSolver<'a> {
    pub(super) const fn new(view: WorkingView<'a>, partition: &'a Partition) -> Self {
        Self { view, partition }
    }

    pub(super) fn solve_optimal_pair(
        &self,
        iterate: &Iterate,
        scaling: &Scaling,
        control: &mut RunControl<'_>,
    ) -> Result<BasisSolve<BasisPair>, Error> {
        let model = self.view.model();
        if model.row_count() == 0 {
            let Some(primal) = reconstruct_primal(
                self.view,
                self.partition,
                iterate,
                scaling,
                ReconMode::Rational,
            )?
            else {
                return Ok(BasisSolve::Singular);
            };
            let lifted =
                IndexVec::try_from_iter(primal.as_slice().iter().copied().map(CertValue::Small))?;
            return Ok(BasisSolve::Solved((lifted, IndexVec::new())));
        }
        let Some((nonbasic_vals, primal_rhs)) =
            build_primal_rhs(self.view, self.partition, iterate, scaling)?
        else {
            return Ok(BasisSolve::Singular);
        };
        let dual_rhs = build_dual_rhs(model, self.partition)?;
        let rhs = RhsPair {
            primal: &primal_rhs,
            dual: &dual_rhs,
        };
        let (p_vals, d_vals) = match self.solve_pair(rhs, control)? {
            BasisSolve::Solved(pair) => pair,
            BasisSolve::Singular => return Ok(BasisSolve::Singular),
            BasisSolve::Overflow => return Ok(BasisSolve::Overflow),
            BasisSolve::Stopped(stop) => return Ok(BasisSolve::Stopped(stop)),
        };
        let primal = assemble_primal(model, self.partition, &nonbasic_vals, &p_vals)?;
        let dual = IndexVec::try_from_iter(d_vals)?;
        Ok(BasisSolve::Solved((primal, dual)))
    }

    pub(super) fn solve_optimal_primal(
        &self,
        iterate: &Iterate,
        scaling: &Scaling,
        control: &mut RunControl<'_>,
    ) -> Result<BasisSolve<IndexVec<LpCol, CertValue>>, Error> {
        let model = self.view.model();
        if model.row_count() == 0 {
            let Some(primal) = reconstruct_primal(
                self.view,
                self.partition,
                iterate,
                scaling,
                ReconMode::Rational,
            )?
            else {
                return Ok(BasisSolve::Singular);
            };
            let lifted =
                IndexVec::try_from_iter(primal.as_slice().iter().copied().map(CertValue::Small))?;
            return Ok(BasisSolve::Solved(lifted));
        }
        let Some((nonbasic_vals, primal_rhs)) =
            build_primal_rhs(self.view, self.partition, iterate, scaling)?
        else {
            return Ok(BasisSolve::Singular);
        };
        let dual_rhs = build_dual_rhs(model, self.partition)?;
        let rhs = RhsPair {
            primal: &primal_rhs,
            dual: &dual_rhs,
        };
        let p_vals = match self.solve_single(SystemHalf::Primal, rhs, control)? {
            BasisSolve::Solved(vals) => vals,
            BasisSolve::Singular => return Ok(BasisSolve::Singular),
            BasisSolve::Overflow => return Ok(BasisSolve::Overflow),
            BasisSolve::Stopped(stop) => return Ok(BasisSolve::Stopped(stop)),
        };
        Ok(BasisSolve::Solved(assemble_primal(
            model,
            self.partition,
            &nonbasic_vals,
            &p_vals,
        )?))
    }

    pub(super) fn solve_farkas(
        &self,
        farkas: &IndexVec<LpRow, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<BasisSolve<Vec<(LpRow, CertValue)>>, Error> {
        let model = self.view.model();
        let dim = model.row_count();
        if dim == 0 {
            return Ok(BasisSolve::Solved(Vec::new()));
        }
        let var_count = model.var_count();
        let mut raw_cb: Vec<f64> = Vec::with_capacity(dim);
        for (_, &col) in self.partition.basic_cols().iter() {
            let dot = match classify_col(var_count, dim, col)? {
                ColumnKind::Structural(lp_col) => {
                    let mut sum = 0.0;
                    if let Some((rows, coeffs)) = model.col(lp_col) {
                        for (&r, &c) in rows.iter().zip(coeffs) {
                            let y = farkas.get(r).copied().ok_or(Error::DimensionMismatch)?;
                            if y.is_finite() {
                                sum += i64_to_f64(c) * y;
                            }
                        }
                    }
                    sum
                }
                ColumnKind::Logical(lp_row) => {
                    let y = farkas
                        .get(lp_row)
                        .copied()
                        .ok_or(Error::DimensionMismatch)?;
                    if y.is_finite() { -y } else { 0.0 }
                }
            };
            raw_cb.push(dot);
        }
        let max_abs = milp_core::util::max_finite_abs(&raw_cb);
        if max_abs <= 0.0 {
            return Ok(BasisSolve::Solved(Vec::new()));
        }
        let mut dual_rhs: Vec<Value> = Vec::with_capacity(dim);
        for &entry in &raw_cb {
            let normalized = entry / max_abs;
            let exact = if (normalized.abs() - 1.0).abs() <= 1e-6 {
                Value::from_i64(if normalized > 0.0 { 1 } else { -1 })
            } else {
                ReconMode::Rational
                    .convert(normalized)
                    .unwrap_or(Value::ZERO)
            };
            dual_rhs.push(exact);
        }
        if dual_rhs.iter().all(Value::is_zero) {
            return Ok(BasisSolve::Solved(Vec::new()));
        }
        let zero_primal = vec![Value::ZERO; dim];
        let rhs = RhsPair {
            primal: &zero_primal,
            dual: &dual_rhs,
        };
        let d_vals = match self.solve_single(SystemHalf::Dual, rhs, control)? {
            BasisSolve::Solved(vals) => vals,
            BasisSolve::Singular => return Ok(BasisSolve::Singular),
            BasisSolve::Overflow => return Ok(BasisSolve::Overflow),
            BasisSolve::Stopped(stop) => return Ok(BasisSolve::Stopped(stop)),
        };
        let mut out = Vec::new();
        for (idx, val) in d_vals.into_iter().enumerate() {
            if !val.is_zero() {
                let row = TableKind::StateRows.key_from_usize::<LpRow>(idx)?;
                out.push((row, val));
            }
        }
        Ok(BasisSolve::Solved(out))
    }

    pub(super) fn solve_recession_ray(
        &self,
        ray: &IndexVec<LpCol, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<BasisSolve<Vec<(LpCol, CertValue)>>, Error> {
        let model = self.view.model();
        let dim = model.row_count();
        let max_abs = milp_core::util::max_finite_abs(ray.as_slice());
        if max_abs <= 0.0 {
            return Ok(BasisSolve::Solved(Vec::new()));
        }
        let mut nonbasic_dir: IndexVec<LpCol, Value> =
            IndexVec::constant(model.var_count(), Value::ZERO);
        let mut primal_rhs: Vec<Value> = vec![Value::ZERO; dim];
        let mut any_nonbasic = false;
        for lp_col in model.bounds().keys() {
            let ext = slot::structural_col(lp_col);
            if self.partition.is_basic(ext) {
                continue;
            }
            let raw = ray.get(lp_col).copied().ok_or(Error::DimensionMismatch)?;
            if !raw.is_finite() || raw.abs() <= ZERO_SNAP_TOL * max_abs {
                continue;
            }
            let Some(val) = ReconMode::Rational.convert(raw / max_abs) else {
                continue;
            };
            if val.is_zero() {
                continue;
            }
            any_nonbasic = true;
            *nonbasic_dir
                .get_mut(lp_col)
                .ok_or(Error::DimensionMismatch)? = val;
            if let Some((rows, coeffs)) = model.col(lp_col) {
                for (&r, &c) in rows.iter().zip(coeffs) {
                    let term = Value::from_i64(c)
                        .checked_mul(&val)
                        .ok_or(Error::ExactOverflow)?;
                    let slot = primal_rhs
                        .get_mut(r.index())
                        .ok_or(Error::DimensionMismatch)?;
                    *slot = slot.checked_sub(&term).ok_or(Error::ExactOverflow)?;
                }
            }
        }
        if !any_nonbasic {
            return Ok(BasisSolve::Solved(Vec::new()));
        }
        let mut dir = IndexVec::try_from_iter(
            nonbasic_dir
                .as_slice()
                .iter()
                .copied()
                .map(CertValue::Small),
        )?;
        if dim > 0 {
            let zero_dual = vec![Value::ZERO; dim];
            let rhs = RhsPair {
                primal: &primal_rhs,
                dual: &zero_dual,
            };
            let basic_vals = match self.solve_single(SystemHalf::Primal, rhs, control)? {
                BasisSolve::Solved(vals) => vals,
                BasisSolve::Singular => return Ok(BasisSolve::Singular),
                BasisSolve::Overflow => return Ok(BasisSolve::Overflow),
                BasisSolve::Stopped(stop) => return Ok(BasisSolve::Stopped(stop)),
            };
            dir = assemble_primal(model, self.partition, &nonbasic_dir, &basic_vals)?;
        }
        let out = dir
            .iter()
            .filter(|(_, val)| !val.is_zero())
            .map(|(col, val)| (col, val.clone()))
            .collect();
        Ok(BasisSolve::Solved(out))
    }

    fn solve_pair(
        &self,
        rhs: RhsPair<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<BasisSolve<RawCertPair>, Error> {
        let model = self.view.model();
        let matrix = BasisMatrix::from_basis(model, self.partition)?;
        let transpose = matrix.transpose(model.row_count())?;
        let p_res = match matrix.solve_elim(rhs.primal, control) {
            Ok(vals) => vals,
            Err(err) => return handle_elim_failure(self.view, self.partition, err, rhs, control),
        };
        let d_res = match transpose.solve_elim(rhs.dual, control) {
            Ok(vals) => vals,
            Err(err) => return handle_elim_failure(self.view, self.partition, err, rhs, control),
        };
        Ok(BasisSolve::Solved((
            p_res.into_iter().map(CertValue::Small).collect(),
            d_res.into_iter().map(CertValue::Small).collect(),
        )))
    }

    fn solve_single(
        &self,
        half: SystemHalf,
        rhs: RhsPair<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<BasisSolve<Vec<CertValue>>, Error> {
        let model = self.view.model();
        let matrix = BasisMatrix::from_basis(model, self.partition)?;
        let res = match half {
            SystemHalf::Primal => matrix.solve_elim(rhs.primal, control),
            SystemHalf::Dual => {
                let transpose = matrix.transpose(model.row_count())?;
                transpose.solve_elim(rhs.dual, control)
            }
        };
        match res {
            Ok(vals) => Ok(BasisSolve::Solved(
                vals.into_iter().map(CertValue::Small).collect(),
            )),
            Err(err) => match handle_elim_failure(self.view, self.partition, err, rhs, control)? {
                BasisSolve::Solved((p, d)) => Ok(BasisSolve::Solved(match half {
                    SystemHalf::Primal => p,
                    SystemHalf::Dual => d,
                })),
                BasisSolve::Singular => Ok(BasisSolve::Singular),
                BasisSolve::Overflow => Ok(BasisSolve::Overflow),
                BasisSolve::Stopped(stop) => Ok(BasisSolve::Stopped(stop)),
            },
        }
    }
}

fn handle_elim_failure(
    view: WorkingView<'_>,
    partition: &Partition,
    err: elim::Error,
    rhs: RhsPair<'_>,
    control: &mut RunControl<'_>,
) -> Result<BasisSolve<RawCertPair>, Error> {
    match classify_elim_error(err)? {
        ElimFailure::Stopped => Ok(BasisSolve::Stopped(
            control.stop_reason().unwrap_or(StopKind::WorkLimit),
        )),
        ElimFailure::Singular => Ok(BasisSolve::Singular),
        ElimFailure::Overflow => {
            #[cfg(feature = "bigint")]
            {
                bigint::solve_pair_bigint(view.model(), partition, rhs.primal, rhs.dual, control)
            }
            #[cfg(not(feature = "bigint"))]
            {
                let _ = (view, partition, rhs);
                Ok(BasisSolve::Overflow)
            }
        }
    }
}
