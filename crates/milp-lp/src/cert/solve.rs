//! Exact basis linear solves sharing one typed sparse [`Coeff`] basis-matrix extractor.
//!
//! Basis convention: structural column `lp_col` is `A[:, lp_col]`; logical column `lp_row` is
//! `-e_{lp_row}` (`A x - s = 0`). Default builds solve over 384-bit [`Value`] via
//! [`milp_exact::elim::solve_sparse`]. Under `feature = "bigint"`, overflow or wide RHS entries
//! escalate to [`milp_exact::linear::SquareSystem`] using denominator-clearing rational-RHS
//! solves with deterministic step limits derived from [`RunControl::remaining_ops`].

#[cfg(feature = "bigint")]
use milp_core::clock::StopKind;
use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::LpRow;
use milp_core::domain::Coeff;
use milp_core::index::{IndexVec, Key};
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::elim::{self, ColIdx};
#[cfg(feature = "bigint")]
use milp_exact::linear::{self, DixonPolicy, Limit, Options, SquareSystem, WorkCounter};
use milp_exact::value::Value;

use super::CertValue;
use crate::error::{Error, Stage};
use crate::lp::{Col, ColumnKind, Position, WorkingView};

/// Pair of exact primal basic values and exact dual row multipliers returned by
/// [`BasisMatrix::solve_pair`].
pub(crate) type BasisPairSolution = (IndexVec<Position, CertValue>, IndexVec<LpRow, CertValue>);

/// Extracted sparse exact basis matrix indexed by [`LpRow`] rows and [`Position`] columns.
pub(crate) struct BasisMatrix {
    rows: IndexVec<LpRow, Vec<(Position, Coeff)>>,
}

impl BasisMatrix {
    /// Extracts the sparse basis matrix corresponding to `basis` from `view`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `basis` length does not match `view` row count or
    /// any column index is invalid.
    pub(crate) fn extract(view: WorkingView<'_>, basis: &[Col]) -> Result<Self, Error> {
        let model = view.model();
        let (dim, var_count) = (model.row_count(), model.var_count());
        if basis.len() != dim || dim == 0 {
            return Err(Error::DimensionMismatch);
        }
        let mut rows: IndexVec<LpRow, Vec<(Position, Coeff)>> =
            IndexVec::try_constant(dim, Vec::new())?;
        for (pos_idx, &col) in basis.iter().enumerate() {
            let pos = Position::new(u32::try_from(pos_idx).map_err(|_| Error::DimensionMismatch)?);
            match col
                .classify(var_count, dim)
                .ok_or(Error::DimensionMismatch)?
            {
                ColumnKind::Structural(lp_col) => {
                    let (col_rows, coeffs) =
                        view.col_entries(lp_col).ok_or(Error::DimensionMismatch)?;
                    for (&lp_row, &coeff) in col_rows.iter().zip(coeffs) {
                        if !coeff.is_zero() {
                            rows.get_mut(lp_row)
                                .ok_or(Error::DimensionMismatch)?
                                .push((pos, coeff));
                        }
                    }
                }
                ColumnKind::Logical(lp_row) => {
                    rows.get_mut(lp_row)
                        .ok_or(Error::DimensionMismatch)?
                        .push((pos, -Coeff::ONE));
                }
            }
        }
        Ok(Self { rows })
    }

    fn dim(&self) -> usize {
        self.rows.len()
    }

    fn transpose(&self) -> Result<IndexVec<Position, Vec<(LpRow, Coeff)>>, Error> {
        let mut transposed: IndexVec<Position, Vec<(LpRow, Coeff)>> =
            IndexVec::try_constant(self.rows.len(), Vec::new())?;
        for (r, entries) in self.rows.iter() {
            for &(c, coeff) in entries {
                transposed
                    .get_mut(c)
                    .ok_or(Error::DimensionMismatch)?
                    .push((r, coeff));
            }
        }
        Ok(transposed)
    }

    /// Solves `B x = rhs` exactly.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::SingularBasis`], [`Error::ExactOverflow`], or
    /// [`Error::LimitReached`].
    pub(crate) fn solve_primal(
        &self,
        rhs: &IndexVec<LpRow, CertValue>,
        control: &mut RunControl<'_>,
    ) -> Result<IndexVec<Position, CertValue>, Error> {
        if rhs.len() != self.dim() {
            return Err(Error::DimensionMismatch);
        }
        control.tallies_mut().exact_solves = control.tallies().exact_solves.saturating_add(1);
        Self::solve_typed(&self.rows, rhs, control)
    }

    /// Solves `B^T y = rhs` exactly.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::SingularBasis`], [`Error::ExactOverflow`], or
    /// [`Error::LimitReached`].
    pub(crate) fn solve_transpose(
        &self,
        rhs: &IndexVec<Position, CertValue>,
        control: &mut RunControl<'_>,
    ) -> Result<IndexVec<LpRow, CertValue>, Error> {
        if rhs.len() != self.dim() {
            return Err(Error::DimensionMismatch);
        }
        let mat_t = self.transpose()?;
        control.tallies_mut().exact_solves = control.tallies().exact_solves.saturating_add(1);
        Self::solve_typed(&mat_t, rhs, control)
    }

    /// Solves both `B x = primal_rhs` and `B^T y = dual_rhs` exactly, sharing one modular
    /// factorization under `feature = "bigint"`.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::SingularBasis`], [`Error::ExactOverflow`], or
    /// [`Error::LimitReached`].
    pub(crate) fn solve_pair(
        &self,
        primal_rhs: &IndexVec<LpRow, CertValue>,
        dual_rhs: &IndexVec<Position, CertValue>,
        control: &mut RunControl<'_>,
    ) -> Result<BasisPairSolution, Error> {
        let dim = self.dim();
        if primal_rhs.len() != dim || dual_rhs.len() != dim {
            return Err(Error::DimensionMismatch);
        }
        control.tallies_mut().exact_solves = control.tallies().exact_solves.saturating_add(1);
        if let (Some(p), Some(d)) = (
            CertValue::narrow_slice(primal_rhs.as_slice()),
            CertValue::narrow_slice(dual_rhs.as_slice()),
        ) {
            match Self::solve_elim_value(&self.rows, &p, control) {
                Ok(x) => match Self::solve_elim_value(&self.transpose()?, &d, control) {
                    Ok(y) => {
                        return Ok((
                            IndexVec::try_from_iter(x.into_iter().map(CertValue::from_value))?,
                            IndexVec::try_from_iter(y.into_iter().map(CertValue::from_value))?,
                        ));
                    }
                    Err(Error::ExactOverflow) => {}
                    Err(err) => return Err(err),
                },
                Err(Error::ExactOverflow) => {}
                Err(err) => return Err(err),
            }
        }
        #[cfg(feature = "bigint")]
        {
            let rows_i64 = Self::to_raw_rows(&self.rows);
            let p_rat: Vec<Rational> = primal_rhs.iter().map(|(_, v)| v.to_rational()).collect();
            let d_rat: Vec<Rational> = dual_rhs.iter().map(|(_, v)| v.to_rational()).collect();
            let solved = Self::run_bounded_exact(control, |opts| {
                SquareSystem::<i64>::solve_pair_with_rational_rhs(
                    dim, &rows_i64, &p_rat, &d_rat, opts,
                )
            })?;
            let x = IndexVec::try_from_iter(
                solved
                    .solution
                    .primal
                    .into_iter()
                    .map(CertValue::from_rational),
            )?;
            let y = IndexVec::try_from_iter(
                solved
                    .solution
                    .dual
                    .into_iter()
                    .map(CertValue::from_rational),
            )?;
            Ok((x, y))
        }
        #[cfg(not(feature = "bigint"))]
        {
            Err(Error::ExactOverflow)
        }
    }

    /// Solves `B^T y = rhs` and returns all nonzero `(LpRow, CertValue)` entries suitable for
    /// [`super::FarkasCertificate::verify`].
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::SingularBasis`], [`Error::ExactOverflow`], or
    /// [`Error::LimitReached`].
    pub(crate) fn solve_farkas(
        &self,
        rhs: &IndexVec<Position, CertValue>,
        control: &mut RunControl<'_>,
    ) -> Result<Vec<(LpRow, CertValue)>, Error> {
        let sol = self.solve_transpose(rhs, control)?;
        Ok(sol
            .iter()
            .filter(|(_, v)| !v.is_zero())
            .map(|(r, v)| (r, v.clone()))
            .collect())
    }

    fn solve_typed<R: Key, C: Key>(
        rows: &IndexVec<R, Vec<(C, Coeff)>>,
        rhs: &IndexVec<R, CertValue>,
        control: &mut RunControl<'_>,
    ) -> Result<IndexVec<C, CertValue>, Error> {
        if let Some(small) = CertValue::narrow_slice(rhs.as_slice()) {
            match Self::solve_elim_value(rows, &small, control) {
                Ok(sol) => {
                    return Ok(IndexVec::try_from_iter(
                        sol.into_iter().map(CertValue::from_value),
                    )?);
                }
                Err(Error::ExactOverflow) => {}
                Err(err) => return Err(err),
            }
        }
        #[cfg(feature = "bigint")]
        {
            let rows_i64 = Self::to_raw_rows(rows);
            let rat_rhs: Vec<Rational> = rhs.iter().map(|(_, v)| v.to_rational()).collect();
            let solved = Self::run_bounded_exact(control, |opts| {
                SquareSystem::<i64>::solve_with_rational_rhs(rows.len(), &rows_i64, &rat_rhs, opts)
            })?;
            Ok(IndexVec::try_from_iter(
                solved.solution.into_iter().map(CertValue::from_rational),
            )?)
        }
        #[cfg(not(feature = "bigint"))]
        {
            Err(Error::ExactOverflow)
        }
    }

    fn solve_elim_value<R: Key, C: Key>(
        rows: &IndexVec<R, Vec<(C, Coeff)>>,
        rhs: &[Value],
        control: &mut RunControl<'_>,
    ) -> Result<Vec<Value>, Error> {
        let converted: Vec<Vec<(ColIdx, Value)>> = rows
            .iter()
            .map(|(_, row)| {
                row.iter()
                    .map(|&(c, v)| (ColIdx::new(c.index()), Value::from_i64(v.get())))
                    .collect()
            })
            .collect();
        match elim::solve_sparse(&converted, rhs, elim::Options::default(), |cost| {
            control.charge_ops(CounterFamily::Factorisation, Ops::new(cost))
        }) {
            Ok(sol) => Ok(sol.values),
            Err(elim::Error::Singular) => Err(Error::SingularBasis),
            Err(elim::Error::Overflow) => Err(Error::ExactOverflow),
            Err(elim::Error::Stopped) => {
                match control.stop_reason().or_else(|| control.check_stop()) {
                    Some(kind) => Err(Error::LimitReached(kind)),
                    None => Err(Error::NumericalFailure {
                        stage: Stage::Certification,
                    }),
                }
            }
            Err(_) => Err(Error::DimensionMismatch),
        }
    }

    #[cfg(feature = "bigint")]
    fn to_raw_rows<R: Key, C: Key>(rows: &IndexVec<R, Vec<(C, Coeff)>>) -> Vec<Vec<(usize, i64)>> {
        rows.iter()
            .map(|(_, row)| row.iter().map(|&(c, v)| (c.index(), v.get())).collect())
            .collect()
    }

    #[cfg(feature = "bigint")]
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "milp_exact::linear::Error is #[non_exhaustive]"
    )]
    fn map_linear_err_with_budget(
        err: linear::Error,
        stop: StopKind,
        budget_tripped: bool,
    ) -> Error {
        match err {
            linear::Error::Singular => Error::SingularBasis,
            linear::Error::LimitReached => Error::LimitReached(stop),
            linear::Error::Cancelled if budget_tripped => Error::LimitReached(StopKind::WorkStop),
            linear::Error::Cancelled => Error::LimitReached(StopKind::Cancelled),
            _ => Error::DimensionMismatch,
        }
    }

    #[cfg(feature = "bigint")]
    fn make_linear_options(budget: &mut WorkCounter, rem_ops: Option<u64>) -> Options<'_> {
        let opts = Options::new().with_work_budget(budget);
        match rem_ops {
            Some(steps) => opts
                .with_dixon(DixonPolicy::AlwaysFirst)
                .with_limit(Limit::Steps(steps)),
            None => opts,
        }
    }

    #[cfg(feature = "bigint")]
    pub(super) fn run_bounded_exact<T>(
        control: &mut RunControl<'_>,
        run: impl FnOnce(Options<'_>) -> Result<T, linear::Error>,
    ) -> Result<T, Error> {
        if let Some(stop) = control.check_stop() {
            return Err(Error::LimitReached(stop));
        }
        let rem_ops = control.remaining_ops(CounterFamily::Factorisation);
        let mut budget = match rem_ops {
            Some(limit) => WorkCounter::with_limit(limit),
            None => WorkCounter::new(),
        };
        let res = run(Self::make_linear_options(&mut budget, rem_ops));
        let budget_tripped = budget.limit_reached();
        let hit_limit = budget_tripped || matches!(res, Err(linear::Error::LimitReached));
        let charged = match (hit_limit, rem_ops) {
            (true, Some(limit)) => budget.ops().max(limit),
            _ => budget.ops(),
        };
        let _ = control.record(CounterFamily::Factorisation, Ops::new(charged));
        let stop = control.check_stop();
        match res {
            Ok(val) => match stop {
                Some(kind) => Err(Error::LimitReached(kind)),
                None => Ok(val),
            },
            Err(err) => Err(Self::map_linear_err_with_budget(
                err,
                stop.unwrap_or(StopKind::WorkStop),
                budget_tripped,
            )),
        }
    }
}
