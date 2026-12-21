//! Exact primal-dual basis reconstruction over `milp-exact` (`dixon` + `linear`).
//!
//! Solves `B x_B = b - A_N x_N` and `B^T y_N = c_B` via p-adic lifting with sparse Markowitz
//! fallback, threading cooperative cancellation (`abort: Option<&clock::CancelToken>`) through
//! both solvers.

use std::collections::BTreeMap;

use num_traits::{One as _, Zero as _};

use milp_core::clock;
use milp_exact::{dixon, linear, number};
use milp_simplex::{bound as simplex_bound, model as simplex_model, session as simplex_session};

use crate::verify;

/// Immutable scaled-space problem view verified against simplex basis snapshots.
pub struct VerifyTarget<'a> {
    /// Scaled-space `(lower, upper)` column bounds (`None` denotes an open side).
    pub prime_bounds: &'a [(Option<i64>, Option<i64>)],
    /// Scaled mirror rows.
    pub rows: &'a [crate::MirrorRow],
    /// Corresponding simplex column identifiers.
    pub col_ids: &'a [simplex_model::column::Id],
    /// Corresponding simplex row identifiers (`None` for tautological empty rows).
    pub row_ids: &'a [Option<simplex_model::row::Id>],
    /// Minimization objective coefficients indexed by column slot.
    pub costs_min: &'a [i64],
    /// Whether to materialize exact dual and reduced-cost vectors.
    pub need_duals: verify::NeedDuals,
}

/// Reconstructed exact primal-dual basis payload returned on verification success.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReconstructedBasis {
    /// Verified primal coordinates and objective.
    pub primal: verify::PrimalCheck,
    /// Exact scaled dual multipliers indexed by row slot (empty when `NeedDuals::ScaledOnly`).
    pub duals_min: Vec<number::Rational>,
    /// Exact scaled reduced costs indexed by column slot (empty when `NeedDuals::ScaledOnly`).
    pub reduced_costs_min: Vec<number::Rational>,
}

/// Fast `i128`-first RHS accumulator that promotes lazily to [`num_bigint::BigInt`] only on overflow.
#[derive(Clone, Debug)]
pub enum RhsAcc {
    /// Inline `i128` accumulator.
    Narrow(i128),
    /// Arbitrary-precision fallback accumulator.
    Wide(num_bigint::BigInt),
}

impl RhsAcc {
    /// Creates an accumulator initialized to `initial`.
    #[must_use]
    pub const fn new(initial: i128) -> Self {
        Self::Narrow(initial)
    }

    /// Subtracts `coeff * val` from the accumulator without overflowing.
    pub fn sub_prod(&mut self, coeff: i64, val: i64) {
        let prod = i128::from(coeff) * i128::from(val);
        match self {
            Self::Narrow(acc) => {
                if let Some(next) = acc.checked_sub(prod) {
                    *acc = next;
                } else {
                    *self =
                        Self::Wide(num_bigint::BigInt::from(*acc) - num_bigint::BigInt::from(prod));
                }
            }
            Self::Wide(acc) => *acc -= num_bigint::BigInt::from(prod),
        }
    }

    /// Consumes the accumulator into a [`num_bigint::BigInt`].
    #[must_use]
    pub fn into_bigint(self) -> num_bigint::BigInt {
        match self {
            Self::Narrow(acc) => num_bigint::BigInt::from(acc),
            Self::Wide(acc) => acc,
        }
    }
}

/// Sparse linear system builder preferring direct `i64` rows and promoting lazily to [`num_bigint::BigInt`]
/// only when duplicate column entries overflow `i64` or indices exceed `u32::MAX`.
pub struct DirectLinearSystem {
    i64_rows: Vec<Vec<(u32, i64)>>,
    wide_rows: Option<Vec<Vec<(usize, num_bigint::BigInt)>>>,
    rhs: Vec<num_bigint::BigInt>,
    nnz: usize,
}

impl DirectLinearSystem {
    /// Creates an empty system with reserved row capacity.
    #[must_use]
    pub fn with_capacity(rows: usize) -> Self {
        Self {
            i64_rows: Vec::with_capacity(rows),
            wide_rows: None,
            rhs: Vec::with_capacity(rows),
            nnz: 0,
        }
    }

    /// Number of rows pushed so far.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.rhs.len()
    }

    /// Total non-zero entries accumulated across pushed rows.
    #[must_use]
    pub const fn nnz(&self) -> usize {
        self.nnz
    }

    /// Appends one equation `sum raw_terms = rhs_val`, coalescing duplicate column indices.
    pub fn push_row(&mut self, raw_terms: &[(usize, i64)], rhs_val: num_bigint::BigInt) {
        self.rhs.push(rhs_val);
        if let Some(wide) = &mut self.wide_rows {
            let row = coalesce_wide_terms(raw_terms);
            self.nnz = self.nnz.saturating_add(row.len());
            wide.push(row);
            return;
        }
        if let Some(row) = build_coalesced_i64_row(raw_terms) {
            self.nnz = self.nnz.saturating_add(row.len());
            self.i64_rows.push(row);
        } else {
            let mut wide: Vec<Vec<(usize, num_bigint::BigInt)>> =
                std::mem::take(&mut self.i64_rows)
                    .into_iter()
                    .map(|r| {
                        r.into_iter()
                            .map(|(col, val)| (col as usize, num_bigint::BigInt::from(val)))
                            .collect()
                    })
                    .collect();
            let row = coalesce_wide_terms(raw_terms);
            self.nnz = self.nnz.saturating_add(row.len());
            wide.push(row);
            self.wide_rows = Some(wide);
        }
    }

    /// Solves the assembled square system via `milp_exact::linear` with `abort` threaded through.
    #[must_use]
    pub fn solve(
        &self,
        unknowns: usize,
        dixon: linear::DixonPolicy,
        limit: linear::Limit,
        abort: Option<&clock::CancelToken>,
    ) -> Option<linear::SolveResult<dixon::ScaledSolution>> {
        let abort_flag = abort.map(clock::CancelToken::as_atomic);
        match &self.wide_rows {
            Some(wide) => linear::solve_bigint_scaled_with(
                unknowns, wide, &self.rhs, dixon, limit, abort_flag,
            ),
            None => linear::solve_i64_scaled_with(
                unknowns,
                &self.i64_rows,
                &self.rhs,
                dixon,
                limit,
                abort_flag,
            ),
        }
    }

    /// Converts all accumulated rows into [`num_rational::BigRational`] equation maps.
    #[must_use]
    pub fn into_rational_equations(
        self,
    ) -> Vec<(
        BTreeMap<usize, num_rational::BigRational>,
        num_rational::BigRational,
    )> {
        match self.wide_rows {
            Some(wide) => wide
                .into_iter()
                .zip(self.rhs)
                .map(|(row, b)| {
                    let map = row
                        .into_iter()
                        .map(|(c, v)| (c, num_rational::BigRational::from_integer(v)))
                        .collect();
                    (map, num_rational::BigRational::from_integer(b))
                })
                .collect(),
            None => self
                .i64_rows
                .into_iter()
                .zip(self.rhs)
                .map(|(row, b)| {
                    let map = row
                        .into_iter()
                        .map(|(c, v)| {
                            (
                                c as usize,
                                num_rational::BigRational::from_integer(num_bigint::BigInt::from(
                                    v,
                                )),
                            )
                        })
                        .collect();
                    (map, num_rational::BigRational::from_integer(b))
                })
                .collect(),
        }
    }
}

/// Converts a scaled integer numerator and shared positive denominator into [`number::Rational`].
#[must_use]
pub fn rational_from_scaled_numerator(
    numer: num_bigint::BigInt,
    common_den: &num_bigint::BigInt,
) -> Option<number::Rational> {
    if common_den.is_zero() {
        return None;
    }
    if common_den.is_one()
        && let Ok(val) = i128::try_from(&numer)
    {
        return Some(number::Rational::from(val));
    }
    number::Rational::from_bigint_parts(numer, common_den.clone()).ok()
}

/// Solves a square `i64`-coefficient primal basis system `B x = rhs` via p-adic Dixon lifting
/// and sparse Markowitz fallback with `abort` threaded into both solvers.
#[must_use]
pub fn solve_primal_basis_system(
    k: usize,
    rows: &[Vec<(u32, i64)>],
    rhs: &[num_bigint::BigInt],
    limit: linear::Limit,
    abort: Option<&clock::CancelToken>,
) -> Option<linear::SolveResult<dixon::ScaledSolution>> {
    let flag = abort.map(clock::CancelToken::as_atomic);
    linear::solve_i64_scaled_with(k, rows, rhs, linear::DixonPolicy::AlwaysFirst, limit, flag)
}

/// Solves a square `i64`-coefficient dual basis system `B^T y = c_B` via p-adic Dixon lifting
/// and sparse Markowitz fallback with `abort` threaded into both solvers.
#[must_use]
pub fn solve_dual_basis_system(
    k: usize,
    bt_rows: &[Vec<(u32, i64)>],
    c_b_rhs: &[num_bigint::BigInt],
    limit: linear::Limit,
    abort: Option<&clock::CancelToken>,
) -> Option<linear::SolveResult<dixon::ScaledSolution>> {
    let flag = abort.map(clock::CancelToken::as_atomic);
    linear::solve_i64_scaled_with(
        k,
        bt_rows,
        c_b_rhs,
        linear::DixonPolicy::AlwaysFirst,
        limit,
        flag,
    )
}

/// Reconstructs and verifies exact primal and dual basis solutions (`B x_B = rhs`, `B^T y_N = c_B`)
/// with unlimited sparse Markowitz fallback.
#[must_use]
pub(crate) fn reconstruct_basis_exact(
    target: &VerifyTarget<'_>,
    sess: &simplex_session::Session,
    basis_snap: &simplex_session::snapshot::Snapshot,
    abort: Option<&clock::CancelToken>,
) -> Option<ReconstructedBasis> {
    reconstruct_basis_exact_with_limit(target, sess, basis_snap, linear::Limit::Unlimited, abort)
}

/// Reconstructs and verifies exact primal and dual basis solutions (`B x_B = rhs`, `B^T y_N = c_B`)
/// with configurable Markowitz fallback `limit` and cooperative `abort`.
#[must_use]
pub(crate) fn reconstruct_basis_exact_with_limit(
    target: &VerifyTarget<'_>,
    sess: &simplex_session::Session,
    basis_snap: &simplex_session::snapshot::Snapshot,
    limit: linear::Limit,
    abort: Option<&clock::CancelToken>,
) -> Option<ReconstructedBasis> {
    if target.col_ids.len() != target.prime_bounds.len()
        || target.costs_min.len() != target.prime_bounds.len()
        || target.rows.len() != target.row_ids.len()
    {
        return None;
    }

    let mut cols = Vec::with_capacity(target.col_ids.len());
    let mut col_statuses = Vec::with_capacity(target.col_ids.len());
    for (&sid, &(lo_opt, hi_opt)) in target.col_ids.iter().zip(target.prime_bounds) {
        let b = sess.bounds(simplex_bound::Target::Column(sid))?;
        let st = basis_snap.status(sid)?;
        cols.push(verify::ActiveCol {
            lower: b.lower(),
            upper: b.upper(),
            free_lower: verify::SideFreedom::from_free(lo_opt.is_none()),
            free_upper: verify::SideFreedom::from_free(hi_opt.is_none()),
        });
        col_statuses.push(st);
    }

    let mut rows_info = Vec::with_capacity(target.rows.len());
    let mut row_statuses = Vec::with_capacity(target.rows.len());
    for (row, opt_rid) in target.rows.iter().zip(target.row_ids) {
        let mut info = verify::make_row_info(&row.terms, row.range, &cols)?;
        let st = match opt_rid {
            Some(rid) => {
                if let Some(steering) = sess.model().steering(simplex_bound::Target::Row(*rid)) {
                    info.free_lower = verify::SideFreedom::from_free(
                        info.free_lower.is_free() || steering.lower.is_steering(),
                    );
                    info.free_upper = verify::SideFreedom::from_free(
                        info.free_upper.is_free() || steering.upper.is_steering(),
                    );
                }
                let rb = sess.bounds(simplex_bound::Target::Row(*rid))?;
                if !info.free_lower.is_free() {
                    info.box_lower = rb.lower();
                }
                if !info.free_upper.is_free() {
                    info.box_upper = rb.upper();
                }
                basis_snap.row_status_at(rid.get())?
            }
            None => simplex_session::snapshot::Status::Basic,
        };
        rows_info.push(info);
        row_statuses.push(st);
    }

    let mut col_to_basic = vec![u32::MAX; cols.len()];
    let mut basic_cols = Vec::new();
    let mut singly_steered = false;
    let mut doubly_steered_nonzero = false;

    for (c_idx, (col, &status)) in cols.iter().zip(&col_statuses).enumerate() {
        match status {
            simplex_session::snapshot::Status::Basic => {
                let b_slot = u32::try_from(basic_cols.len()).ok()?;
                let c_slot = u32::try_from(c_idx).ok()?;
                if let Some(dst) = col_to_basic.get_mut(c_idx) {
                    *dst = b_slot;
                }
                basic_cols.push(c_slot);
            }
            simplex_session::snapshot::Status::Lower if col.free_lower.is_free() => {
                if !col.free_upper.is_free() {
                    singly_steered = true;
                } else if col.lower != 0 {
                    doubly_steered_nonzero = true;
                }
            }
            simplex_session::snapshot::Status::Upper if col.free_upper.is_free() => {
                if !col.free_lower.is_free() {
                    singly_steered = true;
                } else if col.upper != 0 {
                    doubly_steered_nonzero = true;
                }
            }
            simplex_session::snapshot::Status::Lower | simplex_session::snapshot::Status::Upper => {
            }
        }
    }

    let mut nonbasic_rows = Vec::new();
    for (r_idx, &status) in row_statuses.iter().enumerate() {
        if status != simplex_session::snapshot::Status::Basic {
            nonbasic_rows.push(u32::try_from(r_idx).ok()?);
        }
    }

    let initial_steering = if singly_steered {
        verify::SteeringMode::AllowSteered
    } else {
        verify::SteeringMode::ExactOnly
    };
    let nonbasic_vals = verify::collect_nonbasic_vals(&cols, &col_statuses, initial_steering)?;

    let ctx = verify::EvalContext {
        cols: &cols,
        rows: &rows_info,
        costs_min: target.costs_min,
        offset_min: 0,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
        col_to_basic: &col_to_basic,
        nonbasic_rows: &nonbasic_rows,
        need_duals: target.need_duals,
    };

    let k = basic_cols.len();
    if k != nonbasic_rows.len() {
        return reconstruct_rational_fallback(&ctx, &nonbasic_vals, limit, abort);
    }

    if k == 0 {
        let one = num_bigint::BigInt::one();
        let (duals_min, reduced_costs_min) =
            unpack_dual_check(verify::verify_duals(&ctx, &[], &one)?);
        let primal = verify::verify_primals(&ctx, &nonbasic_vals, &[], &one).or_else(|| {
            if singly_steered || !doubly_steered_nonzero {
                return None;
            }
            let steered = verify::collect_nonbasic_vals(
                &cols,
                &col_statuses,
                verify::SteeringMode::AllowSteered,
            )?;
            verify::verify_primals(&ctx, &steered, &[], &one)
        })?;
        return Some(ReconstructedBasis {
            primal,
            duals_min,
            reduced_costs_min,
        });
    }

    let NonbasicRhs {
        rhs: primal_rhs,
        basic_rows: primal_rows,
    } = build_nonbasic_rhs(
        &rows_info,
        &nonbasic_rows,
        &row_statuses,
        &col_to_basic,
        &nonbasic_vals,
        MatrixCollect::WithBasic,
    )?;
    let dual_rhs: Vec<num_bigint::BigInt> = basic_cols
        .iter()
        .map(|&c_slot| {
            let cost = target.costs_min.get(c_slot as usize).copied()?;
            Some(num_bigint::BigInt::from(cost))
        })
        .collect::<Option<Vec<_>>>()?;

    let pair = linear::solve_pair_i64_scaled_with(
        k,
        &primal_rows,
        &primal_rhs,
        &dual_rhs,
        linear::DixonPolicy::AlwaysFirst,
        limit,
        abort.map(clock::CancelToken::as_atomic),
    )?;
    let ((mut x_b_nums, mut x_den), (mut y_n_nums, mut y_den)) = pair.solution;
    verify::normalize_positive_den(&mut x_b_nums, &mut x_den);
    verify::normalize_positive_den(&mut y_n_nums, &mut y_den);

    let (duals_min, reduced_costs_min) =
        unpack_dual_check(verify::verify_duals(&ctx, &y_n_nums, &y_den)?);

    if let Some(primal) = verify::verify_primals(&ctx, &nonbasic_vals, &x_b_nums, &x_den) {
        return Some(ReconstructedBasis {
            primal,
            duals_min,
            reduced_costs_min,
        });
    }

    if !singly_steered && doubly_steered_nonzero {
        let steered_vals = verify::collect_nonbasic_vals(
            &cols,
            &col_statuses,
            verify::SteeringMode::AllowSteered,
        )?;
        let NonbasicRhs {
            rhs: steered_rhs, ..
        } = build_nonbasic_rhs(
            &rows_info,
            &nonbasic_rows,
            &row_statuses,
            &col_to_basic,
            &steered_vals,
            MatrixCollect::RhsOnly,
        )?;
        let solved = solve_primal_basis_system(k, &primal_rows, &steered_rhs, limit, abort)?;
        let (mut x2_nums, mut x2_den) = solved.solution;
        verify::normalize_positive_den(&mut x2_nums, &mut x2_den);
        if let Some(primal) = verify::verify_primals(&ctx, &steered_vals, &x2_nums, &x2_den) {
            return Some(ReconstructedBasis {
                primal,
                duals_min,
                reduced_costs_min,
            });
        }
    }

    None
}

fn unpack_dual_check(check: verify::DualCheck) -> (Vec<number::Rational>, Vec<number::Rational>) {
    match check {
        verify::DualCheck::Exact {
            duals_min,
            reduced_costs_min,
        } => (duals_min, reduced_costs_min),
        verify::DualCheck::VerifiedOnly => (Vec::new(), Vec::new()),
    }
}

#[derive(Clone, Copy)]
enum MatrixCollect {
    WithBasic,
    RhsOnly,
}

struct NonbasicRhs {
    rhs: Vec<num_bigint::BigInt>,
    basic_rows: Vec<Vec<(u32, i64)>>,
}

fn build_nonbasic_rhs(
    rows: &[verify::RowInfo<'_>],
    nonbasic_rows: &[u32],
    row_statuses: &[simplex_session::snapshot::Status],
    col_to_basic: &[u32],
    nonbasic_vals: &[i64],
    collect: MatrixCollect,
) -> Option<NonbasicRhs> {
    let want_basic = matches!(collect, MatrixCollect::WithBasic);
    let mut primal_rhs = Vec::with_capacity(nonbasic_rows.len());
    let mut primal_rows = if want_basic {
        Vec::with_capacity(nonbasic_rows.len())
    } else {
        Vec::new()
    };

    for &r_slot in nonbasic_rows {
        let r_idx = r_slot as usize;
        let row = rows.get(r_idx)?;
        let status = *row_statuses.get(r_idx)?;
        let side = verify::nonbasic_row_side(row, status)?;
        let mut rhs = RhsAcc::new(i128::from(side));
        let mut b_terms = Vec::new();

        for &(c_idx, coeff) in row.terms {
            let &b_slot = col_to_basic.get(c_idx)?;
            if b_slot != u32::MAX {
                if want_basic {
                    b_terms.push((b_slot, coeff));
                }
                continue;
            }
            let &nb_val = nonbasic_vals.get(c_idx)?;
            if nb_val != 0 {
                rhs.sub_prod(coeff, nb_val);
            }
        }

        if want_basic {
            primal_rows.push(b_terms);
        }
        primal_rhs.push(rhs.into_bigint());
    }

    Some(NonbasicRhs {
        rhs: primal_rhs,
        basic_rows: primal_rows,
    })
}

fn reconstruct_rational_fallback(
    ctx: &verify::EvalContext<'_>,
    nonbasic_vals: &[i64],
    limit: linear::Limit,
    abort: Option<&clock::CancelToken>,
) -> Option<ReconstructedBasis> {
    let basic_count = ctx.col_to_basic.iter().filter(|&&b| b != u32::MAX).count();
    if basic_count == 0 && ctx.nonbasic_rows.is_empty() {
        let one = num_bigint::BigInt::one();
        let (duals_min, reduced_costs_min) =
            unpack_dual_check(verify::verify_duals(ctx, &[], &one)?);
        let primal = verify::verify_primals(ctx, nonbasic_vals, &[], &one)?;
        return Some(ReconstructedBasis {
            primal,
            duals_min,
            reduced_costs_min,
        });
    }
    if ctx.nonbasic_rows.len() < basic_count {
        return None;
    }

    let mut eqs: Vec<(
        BTreeMap<usize, num_rational::BigRational>,
        num_rational::BigRational,
    )> = Vec::with_capacity(ctx.nonbasic_rows.len());
    for &r_slot in ctx.nonbasic_rows {
        let r_idx = r_slot as usize;
        let row = ctx.rows.get(r_idx)?;
        let status = *ctx.row_statuses.get(r_idx)?;
        let side = verify::nonbasic_row_side(row, status)?;
        let mut rhs = num_rational::BigRational::from_integer(num_bigint::BigInt::from(side));
        let mut map = BTreeMap::new();
        for &(c_idx, coeff) in row.terms {
            let &b_slot = ctx.col_to_basic.get(c_idx)?;
            if b_slot == u32::MAX {
                let &nb_val = nonbasic_vals.get(c_idx)?;
                if nb_val != 0 {
                    rhs -= num_rational::BigRational::from_integer(
                        num_bigint::BigInt::from(coeff) * num_bigint::BigInt::from(nb_val),
                    );
                }
            } else {
                *map.entry(b_slot as usize)
                    .or_insert_with(num_rational::BigRational::zero) +=
                    num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff));
            }
        }
        eqs.push((map, rhs));
    }

    let flag = abort.map(clock::CancelToken::as_atomic);
    let solved =
        linear::solve_rational_scaled_with(eqs, linear::DixonPolicy::AlwaysFirst, limit, flag)?;
    let (numer_map, mut common_den) = solved.solution;
    if common_den.is_zero() {
        return None;
    }
    let mut x_b_nums = Vec::with_capacity(basic_count);
    for b_idx in 0..basic_count {
        x_b_nums.push(numer_map.get(&b_idx)?.clone());
    }
    verify::normalize_positive_den(&mut x_b_nums, &mut common_den);
    let primal = verify::verify_primals(ctx, nonbasic_vals, &x_b_nums, &common_den)?;

    Some(ReconstructedBasis {
        primal,
        duals_min: Vec::new(),
        reduced_costs_min: Vec::new(),
    })
}

fn build_coalesced_i64_row(raw_terms: &[(usize, i64)]) -> Option<Vec<(u32, i64)>> {
    let mut row: Vec<(u32, i64)> = Vec::with_capacity(raw_terms.len());
    let mut sorted = false;
    for &(slot, coeff) in raw_terms {
        if coeff == 0 {
            continue;
        }
        let col_u32 = u32::try_from(slot).ok()?;
        if let Some((last_col, _)) = row.last()
            && col_u32 <= *last_col
        {
            sorted = true;
        }
        row.push((col_u32, coeff));
    }
    if sorted {
        row.sort_unstable_by_key(|&(col, _)| col);
        let mut out: Vec<(u32, i64)> = Vec::with_capacity(row.len());
        for (col, coeff) in row {
            if let Some((prev_col, prev_val)) = out.last_mut()
                && *prev_col == col
            {
                *prev_val = prev_val.checked_add(coeff)?;
            } else {
                out.push((col, coeff));
            }
        }
        out.retain(|&(_, val)| val != 0);
        Some(out)
    } else {
        Some(row)
    }
}

fn coalesce_wide_terms(raw_terms: &[(usize, i64)]) -> Vec<(usize, num_bigint::BigInt)> {
    let mut map: BTreeMap<usize, num_bigint::BigInt> = BTreeMap::new();
    for &(slot, coeff) in raw_terms {
        if coeff == 0 {
            continue;
        }
        let next = match map.remove(&slot) {
            Some(prev) => prev + coeff,
            None => num_bigint::BigInt::from(coeff),
        };
        if !next.is_zero() {
            map.insert(slot, next);
        }
    }

    map.into_iter().collect()
}
