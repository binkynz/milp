//! Exact primal-dual basis reconstruction over `milp_exact::linear`.
//!
//! Solves `B x_B = b - A_N x_N` and `B^T y_N = c_B` by exact substitution over the triangular
//! border of `B` and p-adic lifting of its core with sparse Markowitz fallback, threading
//! cooperative cancellation (`abort: Option<&clock::CancelToken>`) through both.

mod fallback;
mod peel;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use num_traits::{One as _, Zero as _};

use milp_core::clock;
use milp_exact::{linear, number};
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
    ) -> Option<linear::SolveResult<linear::ScaledSolution>> {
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
) -> Option<linear::SolveResult<linear::ScaledSolution>> {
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
) -> Option<linear::SolveResult<linear::ScaledSolution>> {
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

/// Unreduced exact primal-dual basis witness deferring GCD reduction until both checks pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DeferredBasis {
    /// Unreduced verified primal witness.
    pub(crate) primal: verify::unscale::DeferredPrimal,
    /// Unreduced verified dual witness.
    pub(crate) duals: verify::dual::DeferredDuals,
}

/// Reconstructs and verifies exact primal and dual basis solutions without running `FixedDenomGcd`.
#[must_use]
pub(crate) fn reconstruct_basis_deferred(
    target: &VerifyTarget<'_>,
    sess: &simplex_session::Session,
    basis_snap: &simplex_session::snapshot::Snapshot,
    abort: Option<&clock::CancelToken>,
) -> Option<DeferredBasis> {
    reconstruct_basis_deferred_with_limit(target, sess, basis_snap, linear::Limit::Unlimited, abort)
}

/// Reconstructs and verifies exact primal and dual basis solutions with configurable Markowitz
/// fallback `limit` and cooperative `abort`, keeping unreduced numerators and denominators.
#[must_use]
pub(crate) fn reconstruct_basis_deferred_with_limit(
    target: &VerifyTarget<'_>,
    sess: &simplex_session::Session,
    basis_snap: &simplex_session::snapshot::Snapshot,
    limit: linear::Limit,
    abort: Option<&clock::CancelToken>,
) -> Option<DeferredBasis> {
    if target.col_ids.len() != target.prime_bounds.len()
        || target.costs_min.len() != target.prime_bounds.len()
        || target.rows.len() != target.row_ids.len()
    {
        return None;
    }

    let (cols, col_statuses) = active_columns(target, sess, basis_snap)?;
    let (rows_info, row_statuses) = active_rows(target, &cols, sess, basis_snap)?;
    let partition = ColumnPartition::split(&cols, &col_statuses)?;

    let mut nonbasic_rows = Vec::new();
    for (r_idx, &status) in row_statuses.iter().enumerate() {
        if status != simplex_session::snapshot::Status::Basic {
            nonbasic_rows.push(u32::try_from(r_idx).ok()?);
        }
    }

    // Steered values are a last resort: the initial mode already allows the single-sided ones.
    let (initial_steering, retry_steered) = partition.steering();
    let nonbasic_vals = verify::collect_nonbasic_vals(&cols, &col_statuses, initial_steering)?;
    let ColumnPartition {
        col_to_basic,
        basic_cols,
        ..
    } = partition;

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
        return fallback::reconstruct_rational_fallback_deferred(
            &ctx,
            &nonbasic_vals,
            limit,
            abort,
        );
    }

    if k == 0 {
        let one = num_bigint::BigInt::one();
        let duals = verify::dual::verify_duals_deferred(&ctx, &[], &one)?;
        let (vals, obj) = verify_slack_basis(&ctx, nonbasic_vals, retry_steered, &one)?;
        let primal = pack_deferred_primal(vals, col_to_basic, Vec::new(), one, obj);
        return Some(DeferredBasis { primal, duals });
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

    let ((x_b_nums, x_den), (y_n_nums, y_den)) =
        peel::solve_pair(k, &primal_rows, &primal_rhs, &dual_rhs, limit, abort)?;

    // Check dual signs first without running `FixedDenomGcd` reduction.
    let duals = verify::dual::verify_duals_deferred(&ctx, &y_n_nums, &y_den)?;

    if let Some(obj) =
        verify::primal::verify_primals_deferred(&ctx, &nonbasic_vals, &x_b_nums, &x_den)
    {
        let primal = pack_deferred_primal(nonbasic_vals, col_to_basic, x_b_nums, x_den, obj);
        return Some(DeferredBasis { primal, duals });
    }

    if !retry_steered {
        return None;
    }
    let steered_vals = steered_nonbasic_vals(&ctx)?;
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
    let (mut x_nums, mut x_den) = solved.solution;
    verify::normalize_positive_den(&mut x_nums, &mut x_den);
    let obj = verify::primal::verify_primals_deferred(&ctx, &steered_vals, &x_nums, &x_den)?;
    let primal = pack_deferred_primal(steered_vals, col_to_basic, x_nums, x_den, obj);
    Some(DeferredBasis { primal, duals })
}

type Statuses = Vec<simplex_session::snapshot::Status>;

/// Active box, open sides, and basis status of every column.
fn active_columns(
    target: &VerifyTarget<'_>,
    sess: &simplex_session::Session,
    basis_snap: &simplex_session::snapshot::Snapshot,
) -> Option<(Vec<verify::ActiveCol>, Statuses)> {
    let mut cols = Vec::with_capacity(target.col_ids.len());
    let mut statuses = Vec::with_capacity(target.col_ids.len());
    for (&sid, &(lo_opt, hi_opt)) in target.col_ids.iter().zip(target.prime_bounds) {
        let b = sess.bounds(simplex_bound::Target::Column(sid))?;
        let st = basis_snap.status(sid)?;
        cols.push(verify::ActiveCol {
            lower: b.lower(),
            upper: b.upper(),
            free_lower: verify::SideFreedom::from_free(lo_opt.is_none()),
            free_upper: verify::SideFreedom::from_free(hi_opt.is_none()),
        });
        statuses.push(st);
    }
    Some((cols, statuses))
}

/// Active activity box and basis status of every row, treating steering stand-ins as open sides.
fn active_rows<'a>(
    target: &VerifyTarget<'a>,
    cols: &[verify::ActiveCol],
    sess: &simplex_session::Session,
    basis_snap: &simplex_session::snapshot::Snapshot,
) -> Option<(Vec<verify::RowInfo<'a>>, Statuses)> {
    let mut rows = Vec::with_capacity(target.rows.len());
    let mut statuses = Vec::with_capacity(target.rows.len());
    for (row, opt_rid) in target.rows.iter().zip(target.row_ids) {
        let mut info = verify::make_row_info(&row.terms, row.range, cols)?;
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
        rows.push(info);
        statuses.push(st);
    }
    Some((rows, statuses))
}

/// Basic slot of every column, and how nonbasic columns rest on open sides.
struct ColumnPartition {
    col_to_basic: Vec<u32>,
    basic_cols: Vec<u32>,
    /// Some column rests on an open side while its other side is closed.
    singly_steered: bool,
    /// Some fully open column rests on a non-zero stand-in.
    doubly_steered_nonzero: bool,
}

impl ColumnPartition {
    fn split(
        cols: &[verify::ActiveCol],
        statuses: &[simplex_session::snapshot::Status],
    ) -> Option<Self> {
        let mut out = Self {
            col_to_basic: vec![u32::MAX; cols.len()],
            basic_cols: Vec::new(),
            singly_steered: false,
            doubly_steered_nonzero: false,
        };
        for (c_idx, (col, &status)) in cols.iter().zip(statuses).enumerate() {
            let (rests_open, other_open, value) = match status {
                simplex_session::snapshot::Status::Basic => {
                    let b_slot = u32::try_from(out.basic_cols.len()).ok()?;
                    let c_slot = u32::try_from(c_idx).ok()?;
                    if let Some(dst) = out.col_to_basic.get_mut(c_idx) {
                        *dst = b_slot;
                    }
                    out.basic_cols.push(c_slot);
                    continue;
                }
                simplex_session::snapshot::Status::Lower => {
                    (col.free_lower, col.free_upper, col.lower)
                }
                simplex_session::snapshot::Status::Upper => {
                    (col.free_upper, col.free_lower, col.upper)
                }
            };
            if rests_open.is_free() {
                out.singly_steered |= !other_open.is_free();
                out.doubly_steered_nonzero |= other_open.is_free() && value != 0;
            }
        }
        Some(out)
    }

    /// The steering mode to try first, and whether a retry at steered values can differ from it.
    fn steering(&self) -> (verify::SteeringMode, bool) {
        if self.singly_steered {
            (verify::SteeringMode::AllowSteered, false)
        } else {
            (verify::SteeringMode::ExactOnly, self.doubly_steered_nonzero)
        }
    }
}

/// Verifies the point of a basis without basic columns, retrying at steered values when allowed.
fn verify_slack_basis(
    ctx: &verify::EvalContext<'_>,
    nonbasic_vals: Vec<i64>,
    retry_steered: bool,
    one: &num_bigint::BigInt,
) -> Option<(Vec<i64>, verify::primal::DeferredPrimalObj)> {
    if let Some(obj) = verify::primal::verify_primals_deferred(ctx, &nonbasic_vals, &[], one) {
        return Some((nonbasic_vals, obj));
    }
    if !retry_steered {
        return None;
    }
    let steered = steered_nonbasic_vals(ctx)?;
    let obj = verify::primal::verify_primals_deferred(ctx, &steered, &[], one)?;
    Some((steered, obj))
}

fn steered_nonbasic_vals(ctx: &verify::EvalContext<'_>) -> Option<Vec<i64>> {
    verify::collect_nonbasic_vals(
        ctx.cols,
        ctx.col_statuses,
        verify::SteeringMode::AllowSteered,
    )
}

fn pack_deferred_primal(
    nonbasic_vals: Vec<i64>,
    col_to_basic: Vec<u32>,
    x_b_nums: Vec<num_bigint::BigInt>,
    x_den: num_bigint::BigInt,
    obj: verify::primal::DeferredPrimalObj,
) -> verify::unscale::DeferredPrimal {
    match obj {
        verify::primal::DeferredPrimalObj::Small {
            x_b_nums: x_small,
            x_den: den_small,
            objective_min_num,
        } => verify::unscale::DeferredPrimal::Small {
            nonbasic_vals,
            col_to_basic,
            x_b_nums: x_small,
            objective_min_num,
            x_den: den_small,
        },
        verify::primal::DeferredPrimalObj::Big { objective_min_num } => {
            verify::unscale::DeferredPrimal::Big {
                nonbasic_vals,
                col_to_basic,
                x_b_nums,
                objective_min_num,
                x_den,
            }
        }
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
        let mut b_terms = if want_basic {
            Vec::with_capacity(row.terms.len())
        } else {
            Vec::new()
        };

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
                let next = prev_val.checked_add(coeff)?;
                if next == 0 {
                    out.pop();
                } else {
                    *prev_val = next;
                }
            } else {
                out.push((col, coeff));
            }
        }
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
        match map.entry(slot) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(num_bigint::BigInt::from(coeff));
            }
            std::collections::btree_map::Entry::Occupied(mut entry) => {
                *entry.get_mut() += coeff;
                if entry.get().is_zero() {
                    entry.remove();
                }
            }
        }
    }

    map.into_iter().collect()
}
