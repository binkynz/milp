//! Exact basis linear solves sharing one `i64` basis-matrix extractor.
//!
//! Basis convention: structural column `lp_col` is `A[:, lp_col]`; logical column `lp_row` is
//! `-e_{lp_row}` (`A x - s = 0`). Default builds solve over 384-bit [`Value`] via
//! [`milp_exact::elim::solve_sparse`]. Under `feature = "bigint"`, overflow or wide RHS entries
//! escalate to [`milp_exact::linear::SquareSystem`] with deterministic step limits derived from
//! [`RunControl::remaining_factor_ops`].

#[cfg(feature = "bigint")]
use milp_core::clock::StopKind;
use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::LpRow;
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::elim::{self, ColIdx};
#[cfg(feature = "bigint")]
use milp_exact::linear::{self, DixonPolicy, Limit, Options, ScaledSolution, WorkCounter};
use milp_exact::value::Value;

use super::CertValue;
use crate::error::{Error, Stage};
use crate::lp::{Col, ColumnKind, WorkingView};

/// Extracted sparse `i64` basis matrix supporting exact primal, transpose, paired, and Farkas
/// linear solves.
pub(crate) struct BasisMatrix {
    rows: Vec<Vec<(usize, i64)>>,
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
        let mut rows = vec![Vec::new(); dim];
        for (pos, &col) in basis.iter().enumerate() {
            match col
                .classify(var_count, dim)
                .ok_or(Error::DimensionMismatch)?
            {
                ColumnKind::Structural(lp_col) => {
                    let (col_rows, coeffs) =
                        view.col_entries(lp_col).ok_or(Error::DimensionMismatch)?;
                    for (&lp_row, &coeff) in col_rows.iter().zip(coeffs) {
                        if !coeff.is_zero() {
                            rows.get_mut(lp_row.index())
                                .ok_or(Error::DimensionMismatch)?
                                .push((pos, coeff.get()));
                        }
                    }
                }
                ColumnKind::Logical(lp_row) => {
                    rows.get_mut(lp_row.index())
                        .ok_or(Error::DimensionMismatch)?
                        .push((pos, -1));
                }
            }
        }
        Ok(Self { rows })
    }

    fn dim(&self) -> usize {
        self.rows.len()
    }

    fn transpose(&self) -> Result<Self, Error> {
        let mut transposed = vec![Vec::new(); self.rows.len()];
        for (r, entries) in self.rows.iter().enumerate() {
            for &(c, coeff) in entries {
                transposed
                    .get_mut(c)
                    .ok_or(Error::DimensionMismatch)?
                    .push((r, coeff));
            }
        }
        Ok(Self { rows: transposed })
    }

    fn solve(
        &self,
        rhs: &[CertValue],
        control: &mut RunControl<'_>,
    ) -> Result<Vec<CertValue>, Error> {
        if let Some(small) = CertValue::narrow_slice(rhs) {
            match self.solve_elim_value(&small, control) {
                Ok(sol) => return Ok(sol.into_iter().map(CertValue::from_value).collect()),
                Err(Error::ExactOverflow) => {}
                Err(err) => return Err(err),
            }
        }
        #[cfg(feature = "bigint")]
        {
            self.solve_single_bigint(rhs, control)
        }
        #[cfg(not(feature = "bigint"))]
        {
            Err(Error::ExactOverflow)
        }
    }

    fn solve_elim_value(
        &self,
        rhs: &[Value],
        control: &mut RunControl<'_>,
    ) -> Result<Vec<Value>, Error> {
        let converted: Vec<Vec<(ColIdx, Value)>> = self
            .rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&(c, v)| (ColIdx::new(c), Value::from_i64(v)))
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
    fn solve_single_bigint(
        &self,
        rhs: &[CertValue],
        control: &mut RunControl<'_>,
    ) -> Result<Vec<CertValue>, Error> {
        use milp_exact::linear::SquareSystem;

        let rhs_denom = common_denom_bigint(rhs)?;
        let int_rhs: Vec<_> = rhs
            .iter()
            .map(|v| (v.to_rational() * &rhs_denom).numerator().into_owned())
            .collect();
        let system = SquareSystem::<i64>::new(self.rows.len(), &self.rows, &int_rhs)
            .map_err(|err| map_linear_err_with_budget(err, StopKind::WorkStop, false))?;
        let solved = run_bounded_exact(control, |opts| system.solve_scaled(opts))?;
        unscale_solution(&solved.solution, &rhs_denom)
    }

    #[cfg(feature = "bigint")]
    fn solve_pair_bigint(
        &self,
        primal_rhs: &[CertValue],
        dual_rhs: &[CertValue],
        control: &mut RunControl<'_>,
    ) -> Result<(Vec<CertValue>, Vec<CertValue>), Error> {
        use milp_exact::linear::SquareSystem;

        let (p_denom, d_denom) = (
            common_denom_bigint(primal_rhs)?,
            common_denom_bigint(dual_rhs)?,
        );
        let p_int: Vec<_> = primal_rhs
            .iter()
            .map(|v| (v.to_rational() * &p_denom).numerator().into_owned())
            .collect();
        let d_int: Vec<_> = dual_rhs
            .iter()
            .map(|v| (v.to_rational() * &d_denom).numerator().into_owned())
            .collect();
        let system = SquareSystem::<i64>::new(self.rows.len(), &self.rows, &p_int)
            .map_err(|err| map_linear_err_with_budget(err, StopKind::WorkStop, false))?;
        let solved = run_bounded_exact(control, |opts| system.solve_pair(&d_int, opts))?;
        Ok((
            unscale_solution(&solved.solution.primal, &p_denom)?,
            unscale_solution(&solved.solution.dual, &d_denom)?,
        ))
    }
    /// Solves `B x = rhs` exactly.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::SingularBasis`], [`Error::ExactOverflow`], or
    /// [`Error::LimitReached`].
    pub(crate) fn solve_primal(
        &self,
        rhs: &[CertValue],
        control: &mut RunControl<'_>,
    ) -> Result<Vec<CertValue>, Error> {
        if rhs.len() != self.dim() {
            return Err(Error::DimensionMismatch);
        }
        control.tallies_mut().exact_solves = control.tallies().exact_solves.saturating_add(1);
        self.solve(rhs, control)
    }

    /// Solves `B^T y = rhs` exactly.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::SingularBasis`], [`Error::ExactOverflow`], or
    /// [`Error::LimitReached`].
    pub(crate) fn solve_transpose(
        &self,
        rhs: &[CertValue],
        control: &mut RunControl<'_>,
    ) -> Result<Vec<CertValue>, Error> {
        if rhs.len() != self.dim() {
            return Err(Error::DimensionMismatch);
        }
        let mat_t = self.transpose()?;
        control.tallies_mut().exact_solves = control.tallies().exact_solves.saturating_add(1);
        mat_t.solve(rhs, control)
    }

    /// Solves both `B x = primal_rhs` and `B^T y = dual_rhs` exactly, sharing one modular
    /// factorization under `feature = "bigint"`.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::SingularBasis`], [`Error::ExactOverflow`], or
    /// [`Error::LimitReached`].
    pub(crate) fn solve_pair(
        &self,
        primal_rhs: &[CertValue],
        dual_rhs: &[CertValue],
        control: &mut RunControl<'_>,
    ) -> Result<(Vec<CertValue>, Vec<CertValue>), Error> {
        let dim = self.dim();
        if primal_rhs.len() != dim || dual_rhs.len() != dim {
            return Err(Error::DimensionMismatch);
        }
        control.tallies_mut().exact_solves = control.tallies().exact_solves.saturating_add(1);
        if let (Some(p), Some(d)) = (
            CertValue::narrow_slice(primal_rhs),
            CertValue::narrow_slice(dual_rhs),
        ) {
            match self.solve_elim_value(&p, control) {
                Ok(x) => match self.transpose()?.solve_elim_value(&d, control) {
                    Ok(y) => {
                        return Ok((
                            x.into_iter().map(CertValue::from_value).collect(),
                            y.into_iter().map(CertValue::from_value).collect(),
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
            self.solve_pair_bigint(primal_rhs, dual_rhs, control)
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
        rhs: &[CertValue],
        control: &mut RunControl<'_>,
    ) -> Result<Vec<(LpRow, CertValue)>, Error> {
        if rhs.len() != self.dim() {
            return Err(Error::DimensionMismatch);
        }
        let mat_t = self.transpose()?;
        control.tallies_mut().exact_solves = control.tallies().exact_solves.saturating_add(1);
        mat_t
            .solve(rhs, control)?
            .into_iter()
            .enumerate()
            .filter(|(_, v)| !v.is_zero())
            .map(|(i, v)| {
                u32::try_from(i)
                    .map(|r| (LpRow::new(r), v))
                    .map_err(|_| Error::DimensionMismatch)
            })
            .collect()
    }
}

#[cfg(feature = "bigint")]
fn common_denom_bigint(rhs: &[CertValue]) -> Result<Rational, Error> {
    use milp_exact::integer::Integer;

    let mut lcm = Rational::ONE.denominator().into_owned();
    let one = Rational::ONE.denominator().into_owned();
    for value in rhs {
        let den = value.to_rational().denominator().into_owned();
        if den != one {
            let g = lcm.gcd(&den).ok_or(Error::ExactOverflow)?;
            let (q, _) = lcm.div_rem(&g).ok_or(Error::ExactOverflow)?;
            lcm = q.checked_mul(&den).ok_or(Error::ExactOverflow)?;
        }
    }
    Rational::from_bigints(lcm, one).map_err(|_| Error::ExactOverflow)
}

#[cfg(feature = "bigint")]
fn unscale_solution(sol: &ScaledSolution, rhs_denom: &Rational) -> Result<Vec<CertValue>, Error> {
    sol.to_rationals()
        .into_iter()
        .map(|v| {
            (&v / rhs_denom)
                .map(CertValue::from_rational)
                .map_err(|_| Error::ExactOverflow)
        })
        .collect()
}

#[cfg(feature = "bigint")]
#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "milp_exact::linear::Error is #[non_exhaustive]"
)]
fn map_linear_err_with_budget(err: linear::Error, stop: StopKind, budget_tripped: bool) -> Error {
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
    let res = run(make_linear_options(&mut budget, rem_ops));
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
        Err(err) => Err(map_linear_err_with_budget(
            err,
            stop.unwrap_or(StopKind::WorkStop),
            budget_tripped,
        )),
    }
}
