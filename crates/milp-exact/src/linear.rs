//! Unified exact sparse rational linear system solver.
//!
//! Combines p-adic lifting and Wang rational reconstruction ([`crate::dixon`]) with a
//! deterministic, work-bounded sparse Markowitz Gaussian elimination fallback over [`BigRational`].
//! Unlimited calls (and explicit [`DixonPolicy::AlwaysFirst`] calls) attempt p-adic lifting
//! first (clearing per-row denominators when given rational coefficients) and fall back cleanly
//! when the matrix is singular modulo both `2^61 - 1` and `2^61 - 31` or lifting exceeds its
//! Hadamard step budget, while step-limited fallback enforces exact deterministic 64-bit
//! word-operation bounds and cooperative atomic cancellation.
//!
//! # References
//!
//! - John D. Dixon (1982). Exact solution of linear equations using p-adic expansions.
//!   Numerische Mathematik 40(1):137-141.
//! - Paul S. Wang (1981). A p-adic algorithm for univariate partial fractions.
//!   Proc. SYMSAC '81, ACM, pp. 212-217.
//! - Harry M. Markowitz (1957). The elimination form of the inverse and its application to
//!   linear programming. Management Science 3(3):255-269.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::atomic::{AtomicBool, Ordering};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Zero as _};

use crate::{dixon, rational};

/// Deterministic work limit for sparse Markowitz elimination fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Limit {
    /// Unlimited elimination after attempting p-adic Dixon lifting.
    Unlimited,
    /// Caps sparse Markowitz elimination at the given 64-bit word-operation count.
    Steps(u64),
}

/// Policy controlling whether bounded deterministic p-adic Dixon lifting is attempted prior to
/// sparse Markowitz fallback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DixonPolicy {
    /// Attempt p-adic Dixon lifting only when the fallback limit is [`Limit::Unlimited`].
    #[default]
    UnlimitedOnly,
    /// Always attempt bounded multi-prime p-adic Dixon lifting first, falling back to sparse
    /// Markowitz elimination under `limit` only on singularity or step-cap exhaustion.
    AlwaysFirst,
}

/// Solution returned by the exact sparse linear solver paired with fallback work spent.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SolveResult<T> {
    /// Exact solution vector or map.
    pub solution: T,
    /// Word operations spent in sparse Markowitz fallback (`0` when Dixon lifting succeeds).
    pub markowitz_ops: u64,
}

type RationalEquation = (BTreeMap<usize, BigRational>, BigRational);

struct DenseEquation {
    terms: Vec<(usize, BigRational)>,
    rhs: BigRational,
}

struct PivotRow {
    unknown: usize,
    terms: Vec<(usize, BigRational)>,
    rhs: BigRational,
}

/// Solves a square sparse `i64`-coefficient system `A x = b` over the rationals, returning
/// `(numerators, common_denominator)` with `common_denominator > 0`.
pub fn solve_i64_scaled(
    unknowns: usize,
    rows: &[Vec<(u32, i64)>],
    rhs: &[BigInt],
    limit: Limit,
    abort: Option<&AtomicBool>,
) -> Option<SolveResult<dixon::ScaledSolution>> {
    solve_i64_scaled_with(
        unknowns,
        rows,
        rhs,
        DixonPolicy::UnlimitedOnly,
        limit,
        abort,
    )
}

/// Solves a square sparse `i64`-coefficient system `A x = b` over the rationals using `dixon`
/// policy before falling back to sparse Markowitz elimination under `limit`, returning
/// `(numerators, common_denominator)` with `common_denominator > 0`.
pub fn solve_i64_scaled_with(
    unknowns: usize,
    rows: &[Vec<(u32, i64)>],
    rhs: &[BigInt],
    dixon: DixonPolicy,
    limit: Limit,
    abort: Option<&AtomicBool>,
) -> Option<SolveResult<dixon::ScaledSolution>> {
    if is_aborted(abort) || unknowns == 0 || rows.len() != unknowns || rhs.len() != unknowns {
        return None;
    }
    let try_dixon = match dixon {
        DixonPolicy::UnlimitedOnly => limit == Limit::Unlimited,
        DixonPolicy::AlwaysFirst => true,
    };
    if try_dixon && let Some(solution) = dixon::solve_i64_scaled(unknowns, rows, rhs) {
        return Some(SolveResult {
            solution,
            markowitz_ops: 0,
        });
    }

    let equations = build_dense_equations(
        unknowns,
        rows,
        rhs,
        |col| usize::try_from(*col).ok(),
        |val| BigRational::from_integer(BigInt::from(*val)),
    )?;
    solve_markowitz_dense_scaled(unknowns, equations, limit, abort)
}

/// Solves a square sparse `BigInt`-coefficient system `A x = b` over the rationals, returning
/// `(numerators, common_denominator)` with `common_denominator > 0`.
pub fn solve_bigint_scaled(
    unknowns: usize,
    rows: &[Vec<(usize, BigInt)>],
    rhs: &[BigInt],
    limit: Limit,
    abort: Option<&AtomicBool>,
) -> Option<SolveResult<dixon::ScaledSolution>> {
    solve_bigint_scaled_with(
        unknowns,
        rows,
        rhs,
        DixonPolicy::UnlimitedOnly,
        limit,
        abort,
    )
}

/// Solves a square sparse `BigInt`-coefficient system `A x = b` over the rationals using `dixon`
/// policy before falling back to sparse Markowitz elimination under `limit`, returning
/// `(numerators, common_denominator)` with `common_denominator > 0`.
pub fn solve_bigint_scaled_with(
    unknowns: usize,
    rows: &[Vec<(usize, BigInt)>],
    rhs: &[BigInt],
    dixon: DixonPolicy,
    limit: Limit,
    abort: Option<&AtomicBool>,
) -> Option<SolveResult<dixon::ScaledSolution>> {
    if is_aborted(abort) || unknowns == 0 || rows.len() != unknowns || rhs.len() != unknowns {
        return None;
    }
    let try_dixon = match dixon {
        DixonPolicy::UnlimitedOnly => limit == Limit::Unlimited,
        DixonPolicy::AlwaysFirst => true,
    };
    if try_dixon && let Some(solution) = dixon::solve_bigint_scaled(unknowns, rows, rhs) {
        return Some(SolveResult {
            solution,
            markowitz_ops: 0,
        });
    }

    let equations = build_dense_equations(
        unknowns,
        rows,
        rhs,
        |col| Some(*col),
        |val| BigRational::from_integer(val.clone()),
    )?;
    solve_markowitz_dense_scaled(unknowns, equations, limit, abort)
}

/// Solves both `B x = b` and `B^T y = c` over the rationals, sharing a single modular LU
/// factorization under [`Limit::Unlimited`] when p-adic lifting succeeds.
pub fn solve_pair_i64_scaled(
    unknowns: usize,
    primal_rows: &[Vec<(u32, i64)>],
    primal_rhs: &[BigInt],
    dual_rhs: &[BigInt],
    limit: Limit,
    abort: Option<&AtomicBool>,
) -> Option<SolveResult<dixon::ScaledPair>> {
    if is_aborted(abort)
        || unknowns == 0
        || primal_rows.len() != unknowns
        || primal_rhs.len() != unknowns
        || dual_rhs.len() != unknowns
    {
        return None;
    }
    if limit == Limit::Unlimited
        && let Some(solution) =
            dixon::solve_pair_i64_scaled(unknowns, primal_rows, primal_rhs, dual_rhs)
    {
        return Some(SolveResult {
            solution,
            markowitz_ops: 0,
        });
    }

    let primal_eqs = build_dense_equations(
        unknowns,
        primal_rows,
        primal_rhs,
        |col| usize::try_from(*col).ok(),
        |val| BigRational::from_integer(BigInt::from(*val)),
    )?;
    let primal = solve_markowitz_dense_scaled(unknowns, primal_eqs, limit, abort)?;

    let mut dual_rows: Vec<Vec<(usize, i64)>> = vec![Vec::new(); unknowns];
    for (row_idx, row) in primal_rows.iter().enumerate() {
        for &(col, val) in row {
            let col_idx = usize::try_from(col).ok()?;
            dual_rows.get_mut(col_idx)?.push((row_idx, val));
        }
    }
    let dual_eqs = build_dense_equations(
        unknowns,
        &dual_rows,
        dual_rhs,
        |col| Some(*col),
        |val| BigRational::from_integer(BigInt::from(*val)),
    )?;
    let dual_limit = match limit {
        Limit::Unlimited => Limit::Unlimited,
        Limit::Steps(cap) => Limit::Steps(cap.saturating_sub(primal.markowitz_ops)),
    };
    let dual = solve_markowitz_dense_scaled(unknowns, dual_eqs, dual_limit, abort)?;

    Some(SolveResult {
        solution: (primal.solution, dual.solution),
        markowitz_ops: primal.markowitz_ops.saturating_add(dual.markowitz_ops),
    })
}

/// Solves a sparse rational linear system, returning a map from unknown key to exact [`BigRational`].
pub fn solve_rational(
    equations: Vec<RationalEquation>,
    limit: Limit,
    abort: Option<&AtomicBool>,
) -> Option<SolveResult<BTreeMap<usize, BigRational>>> {
    solve_rational_with(equations, DixonPolicy::UnlimitedOnly, limit, abort)
}

/// Solves a sparse rational linear system using `dixon` policy before falling back to sparse
/// Markowitz elimination under `limit`, returning a map from unknown key to exact [`BigRational`].
pub fn solve_rational_with(
    equations: Vec<RationalEquation>,
    dixon: DixonPolicy,
    limit: Limit,
    abort: Option<&AtomicBool>,
) -> Option<SolveResult<BTreeMap<usize, BigRational>>> {
    if is_aborted(abort) {
        return None;
    }
    let try_dixon = match dixon {
        DixonPolicy::UnlimitedOnly => limit == Limit::Unlimited,
        DixonPolicy::AlwaysFirst => true,
    };
    if try_dixon && let Some((nums, common_den)) = try_dixon_rational(&equations) {
        let keys: Vec<usize> = nums.keys().copied().collect();
        let num_vec: Vec<BigInt> = nums.into_values().collect();
        let rat_vec = rational::Rational::to_rationals(&num_vec, &common_den);
        let solution = keys.into_iter().zip(rat_vec).collect();

        return Some(SolveResult {
            solution,
            markowitz_ops: 0,
        });
    }

    let (solution, markowitz_ops) = solve_markowitz(equations, limit, abort)?;

    Some(SolveResult {
        solution,
        markowitz_ops,
    })
}

/// Solves a sparse rational linear system, returning integer numerators sharing a positive common
/// denominator `(numerators_by_key, common_denominator)`.
pub fn solve_rational_scaled(
    equations: Vec<RationalEquation>,
    limit: Limit,
    abort: Option<&AtomicBool>,
) -> Option<SolveResult<(BTreeMap<usize, BigInt>, BigInt)>> {
    solve_rational_scaled_with(equations, DixonPolicy::UnlimitedOnly, limit, abort)
}

/// Solves a sparse rational linear system using `dixon` policy before falling back to sparse
/// Markowitz elimination under `limit`, returning `(numerators_by_key, common_denominator)`.
pub fn solve_rational_scaled_with(
    equations: Vec<RationalEquation>,
    dixon: DixonPolicy,
    limit: Limit,
    abort: Option<&AtomicBool>,
) -> Option<SolveResult<(BTreeMap<usize, BigInt>, BigInt)>> {
    if is_aborted(abort) {
        return None;
    }
    let try_dixon = match dixon {
        DixonPolicy::UnlimitedOnly => limit == Limit::Unlimited,
        DixonPolicy::AlwaysFirst => true,
    };
    if try_dixon && let Some(solution) = try_dixon_rational(&equations) {
        return Some(SolveResult {
            solution,
            markowitz_ops: 0,
        });
    }

    let (solved, markowitz_ops) = solve_markowitz(equations, limit, abort)?;
    let common_den = rational::Rational::common_denom(solved.values());
    let nums = solved
        .into_iter()
        .map(|(key, value)| (key, rational::Rational::scale_to(&value, &common_den)))
        .collect();

    Some(SolveResult {
        solution: (nums, common_den),
        markowitz_ops,
    })
}

#[inline]
fn is_aborted(abort: Option<&AtomicBool>) -> bool {
    abort.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

fn build_dense_equations<C, V>(
    unknowns: usize,
    rows: &[Vec<(C, V)>],
    rhs: &[BigInt],
    col_of: impl Fn(&C) -> Option<usize>,
    val_of: impl Fn(&V) -> BigRational,
) -> Option<Vec<DenseEquation>> {
    let mut equations = Vec::with_capacity(rows.len());
    let mut scratch: Vec<(usize, BigRational)> = Vec::new();
    for (row, target) in rows.iter().zip(rhs) {
        let mut terms = Vec::with_capacity(row.len());
        for (col, val) in row {
            let col_idx = col_of(col)?;
            if col_idx >= unknowns {
                return None;
            }
            let rat = val_of(val);
            if !rat.is_zero() {
                terms.push((col_idx, rat));
            }
        }
        coalesce_sorted_terms(&mut terms, &mut scratch);
        equations.push(DenseEquation {
            terms,
            rhs: BigRational::from_integer(target.clone()),
        });
    }

    Some(equations)
}

fn coalesce_sorted_terms(
    terms: &mut Vec<(usize, BigRational)>,
    scratch: &mut Vec<(usize, BigRational)>,
) {
    if terms.len() <= 1 {
        return;
    }
    let strictly_sorted = terms
        .windows(2)
        .all(|pair| match (pair.first(), pair.get(1)) {
            (Some((a, _)), Some((b, _))) => a < b,
            _ => false,
        });
    if strictly_sorted {
        return;
    }
    terms.sort_by_key(|&(col, _)| col);
    scratch.clear();
    for (col, val) in terms.drain(..) {
        if let Some((last_col, last_val)) = scratch.last_mut()
            && *last_col == col
        {
            *last_val += val;
            if last_val.is_zero() {
                scratch.pop();
            }
        } else if !val.is_zero() {
            scratch.push((col, val));
        }
    }
    std::mem::swap(terms, scratch);
    scratch.clear();
}

fn solve_markowitz_dense_scaled(
    unknowns: usize,
    equations: Vec<DenseEquation>,
    limit: Limit,
    abort: Option<&AtomicBool>,
) -> Option<SolveResult<dixon::ScaledSolution>> {
    let (solved, markowitz_ops) = solve_markowitz_dense(unknowns, equations, limit, abort)?;
    let values: Vec<BigRational> = solved.into_iter().collect::<Option<Vec<_>>>()?;
    if values.len() != unknowns {
        return None;
    }
    let common_den = rational::Rational::common_denom(values.iter());
    let nums = values
        .iter()
        .map(|value| rational::Rational::scale_to(value, &common_den))
        .collect();

    Some(SolveResult {
        solution: (nums, common_den),
        markowitz_ops,
    })
}

fn try_dixon_rational(equations: &[RationalEquation]) -> Option<(BTreeMap<usize, BigInt>, BigInt)> {
    if equations.is_empty() {
        return Some((BTreeMap::new(), BigInt::one()));
    }
    let mut keys = Vec::new();
    for (terms, _) in equations {
        for (&col, val) in terms {
            if !val.is_zero() {
                keys.push(col);
            }
        }
    }
    keys.sort_unstable();
    keys.dedup();
    if keys.len() != equations.len() {
        return None;
    }

    let mut int_rows = Vec::with_capacity(equations.len());
    let mut int_rhs = Vec::with_capacity(equations.len());
    for (terms, rhs) in equations {
        let row_den = rational::Rational::common_denom(terms.values().chain([rhs]));
        let mut row = Vec::with_capacity(terms.len());
        let mut k_idx = 0_usize;
        for (&col, val) in terms {
            if val.is_zero() {
                continue;
            }
            while keys.get(k_idx).is_some_and(|&k| k < col) {
                k_idx += 1;
            }
            if keys.get(k_idx) != Some(&col) {
                return None;
            }
            row.push((k_idx, rational::Rational::scale_to(val, &row_den)));
        }
        int_rows.push(row);
        int_rhs.push(rational::Rational::scale_to(rhs, &row_den));
    }

    let (nums, common_den) = dixon::solve_bigint_scaled(keys.len(), &int_rows, &int_rhs)?;

    Some((keys.into_iter().zip(nums).collect(), common_den))
}

fn solve_markowitz(
    equations: Vec<RationalEquation>,
    limit: Limit,
    abort: Option<&AtomicBool>,
) -> Option<(BTreeMap<usize, BigRational>, u64)> {
    let mut col_keys = Vec::new();
    for (terms, _) in &equations {
        for (&col, val) in terms {
            if !val.is_zero() {
                col_keys.push(col);
            }
        }
    }
    col_keys.sort_unstable();
    col_keys.dedup();

    let mut dense_eqs = Vec::with_capacity(equations.len());
    for (terms, rhs) in equations {
        let mut dense_terms = Vec::with_capacity(terms.len());
        let mut k_idx = 0_usize;
        for (col, val) in terms {
            if val.is_zero() {
                continue;
            }
            while col_keys.get(k_idx).is_some_and(|&k| k < col) {
                k_idx += 1;
            }
            if col_keys.get(k_idx) != Some(&col) {
                return None;
            }
            dense_terms.push((k_idx, val));
        }
        dense_eqs.push(DenseEquation {
            terms: dense_terms,
            rhs,
        });
    }

    let (solved, spent) = solve_markowitz_dense(col_keys.len(), dense_eqs, limit, abort)?;
    let out: BTreeMap<usize, BigRational> = col_keys
        .into_iter()
        .zip(solved)
        .filter_map(|(key, val)| val.map(|v| (key, v)))
        .collect();
    Some((out, spent))
}

struct MarkowitzState {
    rows: Vec<Option<DenseEquation>>,
    row_epoch: Vec<u64>,
    by_len: BinaryHeap<Reverse<(usize, usize, u64)>>,
    col_deg: Vec<usize>,
    col_rows: Vec<Vec<usize>>,
    merge_buf: Vec<(usize, BigRational)>,
}

impl MarkowitzState {
    fn new(num_cols: usize, equations: Vec<DenseEquation>) -> MarkowitzState {
        let num_rows = equations.len();
        let rows: Vec<Option<DenseEquation>> = equations.into_iter().map(Some).collect();
        let row_epoch = vec![0_u64; num_rows];
        let mut by_len = BinaryHeap::with_capacity(num_rows);
        let mut col_deg = vec![0_usize; num_cols];
        let mut col_rows = vec![Vec::new(); num_cols];
        for (row_id, slot) in rows.iter().enumerate() {
            let Some(eq) = slot else {
                continue;
            };
            by_len.push(Reverse((eq.terms.len(), row_id, 0)));
            for &(col, _) in &eq.terms {
                if let Some(deg) = col_deg.get_mut(col) {
                    *deg += 1;
                }
                if let Some(list) = col_rows.get_mut(col) {
                    list.push(row_id);
                }
            }
        }

        MarkowitzState {
            rows,
            row_epoch,
            by_len,
            col_deg,
            col_rows,
            merge_buf: Vec::new(),
        }
    }

    fn eliminate_dependents(
        &mut self,
        unknown: usize,
        pivot_terms: &[(usize, BigRational)],
        pivot_rhs: &BigRational,
        dependents: &[usize],
    ) {
        for &dep_id in dependents {
            let Some(slot) = self.rows.get_mut(dep_id) else {
                continue;
            };
            let Some(mut dep) = slot.take() else {
                continue;
            };
            let Ok(unk_idx) = dep.terms.binary_search_by_key(&unknown, |&(col, _)| col) else {
                *slot = Some(dep);
                continue;
            };
            let old_len = dep.terms.len();
            let factor = dep
                .terms
                .get(unk_idx)
                .map(|(_, val)| val.clone())
                .unwrap_or_else(BigRational::zero);
            self.merge_buf.clear();

            {
                let mut dep_iter = dep
                    .terms
                    .drain(..)
                    .filter(|&(col, _)| col != unknown)
                    .peekable();
                let mut piv_iter = pivot_terms.iter().peekable();

                loop {
                    match (dep_iter.peek(), piv_iter.peek()) {
                        (Some(&(d_col, _)), Some(&&(p_col, _))) => {
                            if d_col < p_col {
                                if let Some(term) = dep_iter.next() {
                                    self.merge_buf.push(term);
                                }
                            } else if p_col < d_col {
                                if let Some((p_col, p_coeff)) = piv_iter.next() {
                                    let entry = -(&factor * p_coeff);
                                    if !entry.is_zero() {
                                        self.merge_buf.push((*p_col, entry));
                                        if let Some(deg) = self.col_deg.get_mut(*p_col) {
                                            *deg += 1;
                                        }
                                        if let Some(list) = self.col_rows.get_mut(*p_col) {
                                            list.push(dep_id);
                                        }
                                    }
                                }
                            } else if let (Some((d_col, d_val)), Some((_, p_coeff))) =
                                (dep_iter.next(), piv_iter.next())
                            {
                                let entry = d_val - &factor * p_coeff;
                                if !entry.is_zero() {
                                    self.merge_buf.push((d_col, entry));
                                } else if let Some(deg) = self.col_deg.get_mut(d_col) {
                                    *deg = deg.saturating_sub(1);
                                }
                            }
                        }
                        (Some(_), None) => {
                            self.merge_buf.extend(dep_iter);
                            break;
                        }
                        (None, Some(_)) => {
                            for (p_col, p_coeff) in piv_iter {
                                let entry = -(&factor * p_coeff);
                                if !entry.is_zero() {
                                    self.merge_buf.push((*p_col, entry));
                                    if let Some(deg) = self.col_deg.get_mut(*p_col) {
                                        *deg += 1;
                                    }
                                    if let Some(list) = self.col_rows.get_mut(*p_col) {
                                        list.push(dep_id);
                                    }
                                }
                            }
                            break;
                        }
                        (None, None) => break,
                    }
                }
            }

            std::mem::swap(&mut dep.terms, &mut self.merge_buf);
            self.merge_buf.clear();
            dep.rhs -= factor * pivot_rhs;
            let new_len = dep.terms.len();
            if new_len != old_len
                && let Some(epoch) = self.row_epoch.get_mut(dep_id)
            {
                *epoch = epoch.wrapping_add(1);
                self.by_len.push(Reverse((new_len, dep_id, *epoch)));
            }
            *slot = Some(dep);
        }
    }
}

fn solve_markowitz_dense(
    num_cols: usize,
    equations: Vec<DenseEquation>,
    limit: Limit,
    abort: Option<&AtomicBool>,
) -> Option<(Vec<Option<BigRational>>, u64)> {
    let mut spent = 0_u64;
    let mut state = MarkowitzState::new(num_cols, equations);

    let mut pivots: Vec<PivotRow> = Vec::new();
    while let Some(Reverse((_, row_id, epoch))) = state.by_len.pop() {
        if is_aborted(abort) {
            return None;
        }
        if state.row_epoch.get(row_id).copied() != Some(epoch) {
            continue;
        }
        let Some(eq) = state.rows.get_mut(row_id).and_then(Option::take) else {
            continue;
        };
        for &(col, _) in &eq.terms {
            if let Some(deg) = state.col_deg.get_mut(col) {
                *deg = deg.saturating_sub(1);
            }
        }
        let Some((unknown, _)) = eq
            .terms
            .iter()
            .map(|&(col, _)| (col, state.col_deg.get(col).copied().unwrap_or(0)))
            .min_by_key(|&(col, deg)| (deg, col))
        else {
            if !eq.rhs.is_zero() {
                return None;
            }
            continue;
        };
        let piv_pos = eq
            .terms
            .binary_search_by_key(&unknown, |&(col, _)| col)
            .ok()?;
        let mut coefficient = BigRational::zero();
        let mut normalized_terms = Vec::with_capacity(eq.terms.len().saturating_sub(1));
        for (idx, (col, coeff)) in eq.terms.into_iter().enumerate() {
            if idx == piv_pos {
                coefficient = coeff;
            } else {
                normalized_terms.push((col, coeff));
            }
        }
        for (_, coeff) in &mut normalized_terms {
            *coeff = &*coeff / &coefficient;
        }
        let normalized_rhs = eq.rhs / &coefficient;
        let mut dependents = state
            .col_rows
            .get_mut(unknown)
            .map(std::mem::take)
            .unwrap_or_default();
        dependents.sort_unstable();
        dependents.dedup();

        if !dependents.is_empty() {
            let pivot_words = 2_u64.saturating_add(
                normalized_terms
                    .iter()
                    .map(|(_, coeff)| coeff)
                    .chain([&normalized_rhs])
                    .map(rational_words)
                    .fold(0_u64, u64::saturating_add),
            );
            for &dep_id in &dependents {
                if let Some(Some(dep)) = state.rows.get(dep_id)
                    && let Ok(idx) = dep.terms.binary_search_by_key(&unknown, |&(col, _)| col)
                    && let Some((_, factor)) = dep.terms.get(idx)
                {
                    spent =
                        spent.saturating_add(rational_words(factor).saturating_mul(pivot_words));
                }
            }
            if let Limit::Steps(cap) = limit
                && spent > cap
            {
                return None;
            }
            state.eliminate_dependents(unknown, &normalized_terms, &normalized_rhs, &dependents);
        }

        pivots.push(PivotRow {
            unknown,
            terms: normalized_terms,
            rhs: normalized_rhs,
        });
    }

    let solved = back_substitute_dense(num_cols, &pivots)?;

    Some((solved, spent))
}

fn back_substitute_dense(num_cols: usize, pivots: &[PivotRow]) -> Option<Vec<Option<BigRational>>> {
    let mut solved: Vec<Option<BigRational>> = vec![None; num_cols];
    for pivot in pivots.iter().rev() {
        let mut value = pivot.rhs.clone();
        for (other, coeff) in &pivot.terms {
            let known = solved.get(*other).and_then(Option::as_ref)?;
            value -= coeff * known;
        }
        let dst = solved.get_mut(pivot.unknown)?;
        *dst = Some(value);
    }
    Some(solved)
}

#[inline]
fn rational_words(value: &BigRational) -> u64 {
    (value.numer().bits() / 64) + (value.denom().bits() / 64) + 2
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, Ordering};

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::Zero as _;
    use proptest::prelude::*;

    use crate::{dixon, linear, rational};

    fn rat(numer: i64, denom: i64) -> BigRational {
        BigRational::new(BigInt::from(numer), BigInt::from(denom))
    }

    #[test]
    fn singular_inconsistent_and_step_limited_systems_return_none() {
        let singular_rows = vec![vec![(0_u32, 2_i64), (1, 4)], vec![(0, 1), (1, 2)]];
        let singular_rhs = vec![BigInt::from(6), BigInt::from(3)];
        assert_eq!(
            linear::solve_i64_scaled(
                2,
                &singular_rows,
                &singular_rhs,
                linear::Limit::Unlimited,
                None
            ),
            None
        );

        let inconsistent_eqs = vec![
            (BTreeMap::from([(0, rat(1, 1)), (1, rat(1, 1))]), rat(2, 1)),
            (BTreeMap::from([(0, rat(2, 1)), (1, rat(2, 1))]), rat(5, 1)),
        ];
        assert_eq!(
            linear::solve_rational(inconsistent_eqs, linear::Limit::Unlimited, None),
            None
        );

        let eqs = vec![
            (BTreeMap::from([(0, rat(2, 1)), (1, rat(1, 1))]), rat(5, 1)),
            (
                BTreeMap::from([(0, rat(4, 1)), (1, rat(2, 1)), (2, rat(3, 1))]),
                rat(13, 1),
            ),
            (BTreeMap::from([(1, rat(1, 1)), (2, rat(-1, 1))]), rat(1, 1)),
        ];
        assert_eq!(
            linear::solve_rational(eqs.clone(), linear::Limit::Steps(1), None),
            None
        );
        let limited_ok = linear::solve_rational(eqs, linear::Limit::Steps(100), None).unwrap();
        assert_eq!(limited_ok.solution.get(&0), Some(&rat(3, 2)));
        assert_eq!(limited_ok.solution.get(&1), Some(&rat(2, 1)));
        assert_eq!(limited_ok.solution.get(&2), Some(&rat(1, 1)));
        assert!(limited_ok.markowitz_ops > 0);
    }

    #[test]
    fn rational_coefficients_solve_via_dixon_and_markowitz() {
        let eqs = vec![
            (
                BTreeMap::from([(10, rat(1, 2)), (20, rat(1, 3))]),
                rat(5, 6),
            ),
            (
                BTreeMap::from([(10, rat(3, 4)), (20, rat(-1, 2))]),
                rat(1, 4),
            ),
        ];
        let dixon_res =
            linear::solve_rational(eqs.clone(), linear::Limit::Unlimited, None).unwrap();
        assert_eq!(dixon_res.markowitz_ops, 0);
        assert_eq!(dixon_res.solution.get(&10), Some(&rat(1, 1)));
        assert_eq!(dixon_res.solution.get(&20), Some(&rat(1, 1)));

        let scaled_res =
            linear::solve_rational_scaled(eqs, linear::Limit::Unlimited, None).unwrap();
        assert_eq!(scaled_res.markowitz_ops, 0);
        assert_eq!(scaled_res.solution.0.get(&10), Some(&BigInt::from(1)));
        assert_eq!(scaled_res.solution.0.get(&20), Some(&BigInt::from(1)));
        assert_eq!(scaled_res.solution.1, BigInt::from(1));
    }

    #[test]
    fn det_divisible_by_dixon_primes_falls_back_cleanly_while_single_prime_uses_secondary() {
        let p1 = i64::try_from(dixon::PRIME).unwrap();
        let p2 = i64::try_from(dixon::SECONDARY_PRIME).unwrap();

        // Single-prime singular (det == 0 mod PRIME, nonzero mod SECONDARY_PRIME) solves in Dixon.
        let single_rows = vec![vec![(0_u32, p1), (1, 0)], vec![(0, 1), (1, 1)]];
        let rhs = vec![BigInt::from(3), BigInt::from(2)];
        let dixon_res =
            linear::solve_i64_scaled(2, &single_rows, &rhs, linear::Limit::Unlimited, None)
                .unwrap();
        assert_eq!(dixon_res.markowitz_ops, 0);
        assert_eq!(
            rational::Rational::to_rationals(&dixon_res.solution.0, &dixon_res.solution.1),
            vec![rat(3, p1), rat(2 * p1 - 3, p1)]
        );

        // Dual-prime singular (det divisible by both PRIME and SECONDARY_PRIME) forces Markowitz.
        let both_rows = vec![vec![(0_u32, p1), (1, 0)], vec![(0, 1), (1, p2)]];
        assert_eq!(dixon::solve_i64_scaled(2, &both_rows, &rhs), None);
        let res =
            linear::solve_i64_scaled(2, &both_rows, &rhs, linear::Limit::Unlimited, None).unwrap();
        assert!(res.markowitz_ops > 0);
        let (nums, den) = res.solution;
        let rats = rational::Rational::to_rationals(&nums, &den);
        let p1_p2 = BigInt::from(p1) * BigInt::from(p2);
        let expected_both = vec![
            rat(3, p1),
            BigRational::new(BigInt::from(2 * p1 - 3), p1_p2.clone()),
        ];
        assert_eq!(rats, expected_both);

        let big_rows = vec![
            vec![(0_usize, p1_p2.clone()), (1, BigInt::zero())],
            vec![(0, BigInt::from(1)), (1, BigInt::from(1))],
        ];
        let big_res =
            linear::solve_bigint_scaled(2, &big_rows, &rhs, linear::Limit::Unlimited, None)
                .unwrap();
        assert!(big_res.markowitz_ops > 0);
        assert_eq!(
            rational::Rational::to_rationals(&big_res.solution.0, &big_res.solution.1),
            vec![
                BigRational::new(BigInt::from(3), p1_p2.clone()),
                BigRational::new(&p1_p2 * 2_i64 - 3_i64, p1_p2.clone()),
            ]
        );

        let dual_rhs = vec![BigInt::from(5), BigInt::from(7)];
        let pair_res = linear::solve_pair_i64_scaled(
            2,
            &both_rows,
            &rhs,
            &dual_rhs,
            linear::Limit::Unlimited,
            None,
        )
        .unwrap();
        assert!(pair_res.markowitz_ops > 0);
        let ((p_nums, p_den), (d_nums, d_den)) = pair_res.solution;
        assert_eq!(
            rational::Rational::to_rationals(&p_nums, &p_den),
            expected_both
        );
        assert_eq!(
            rational::Rational::to_rationals(&d_nums, &d_den),
            vec![
                BigRational::new(BigInt::from(p2) * 5_i64 - 7_i64, p1_p2),
                rat(7, p2),
            ]
        );
    }

    #[test]
    fn abort_flag_stops_solver_cleanly() {
        let p = i64::try_from(dixon::PRIME).unwrap();
        let rows = vec![vec![(0_u32, p)], vec![(0, 1), (1, 1)]];
        let rhs = vec![BigInt::from(1), BigInt::from(2)];

        let flag = AtomicBool::new(true);
        assert_eq!(
            linear::solve_i64_scaled(2, &rows, &rhs, linear::Limit::Unlimited, Some(&flag)),
            None
        );

        let eqs = vec![
            (BTreeMap::from([(0, rat(2, 1)), (1, rat(1, 1))]), rat(5, 1)),
            (BTreeMap::from([(0, rat(1, 1)), (1, rat(3, 1))]), rat(5, 1)),
        ];
        assert_eq!(
            linear::solve_rational(eqs, linear::Limit::Unlimited, Some(&flag)),
            None
        );
        assert!(flag.load(Ordering::Relaxed));
    }

    #[test]
    fn sparse_permuted_duplicate_and_singular_systems_match_exact_solutions() {
        // Duplicate and unsorted column indices (including cancellation to zero) in Markowitz path.
        let p1 = i64::try_from(dixon::PRIME).unwrap();
        let p2 = i64::try_from(dixon::SECONDARY_PRIME).unwrap();
        let rows = vec![
            vec![(2_u32, 1_i64), (0, p1), (2, -1), (1, 3), (1, -3)],
            vec![(1, p2), (0, 1), (2, 1), (2, -1)],
            vec![(2, 4), (0, 0), (1, -1)],
        ];
        let rhs = vec![BigInt::from(2 * p1), BigInt::from(2 + p2), BigInt::from(11)];
        let res = linear::solve_i64_scaled(3, &rows, &rhs, linear::Limit::Unlimited, None).unwrap();
        assert!(res.markowitz_ops > 0);
        let sol = rational::Rational::to_rationals(&res.solution.0, &res.solution.1);
        assert_eq!(sol, vec![rat(2, 1), rat(1, 1), rat(3, 1)]);

        // Step-limit boundary: exact ops succeeds, ops - 1 returns None.
        let eqs = vec![
            (
                BTreeMap::from([(10, rat(1, 1)), (20, rat(2, 1)), (30, rat(1, 1))]),
                rat(8, 1),
            ),
            (
                BTreeMap::from([(10, rat(2, 1)), (20, rat(1, 1)), (40, rat(3, 1))]),
                rat(16, 1),
            ),
            (
                BTreeMap::from([(20, rat(1, 1)), (30, rat(-1, 1)), (40, rat(1, 1))]),
                rat(3, 1),
            ),
            (
                BTreeMap::from([(10, rat(1, 1)), (30, rat(1, 1)), (40, rat(2, 1))]),
                rat(12, 1),
            ),
        ];
        let full = linear::solve_rational(eqs.clone(), linear::Limit::Steps(10_000), None).unwrap();
        assert_eq!(full.solution.get(&10), Some(&rat(1, 1)));
        assert_eq!(full.solution.get(&20), Some(&rat(2, 1)));
        assert_eq!(full.solution.get(&30), Some(&rat(3, 1)));
        assert_eq!(full.solution.get(&40), Some(&rat(4, 1)));
        let exact_cap =
            linear::solve_rational(eqs.clone(), linear::Limit::Steps(full.markowitz_ops), None)
                .unwrap();
        assert_eq!(exact_cap.solution, full.solution);
        assert_eq!(
            linear::solve_rational(eqs, linear::Limit::Steps(full.markowitz_ops - 1), None),
            None
        );

        // Singular 3x3 with a redundant zeroed row after elimination.
        let singular_eqs = vec![
            (BTreeMap::from([(0, rat(1, 1)), (1, rat(2, 1))]), rat(3, 1)),
            (BTreeMap::from([(1, rat(1, 1)), (2, rat(1, 1))]), rat(2, 1)),
            (
                BTreeMap::from([(0, rat(1, 1)), (1, rat(3, 1)), (2, rat(1, 1))]),
                rat(5, 1),
            ),
        ];
        assert_eq!(
            linear::solve_rational(singular_eqs, linear::Limit::Unlimited, None),
            None
        );
    }

    #[test]
    fn dixon_always_first_solves_under_step_cap_and_falls_back_on_dual_prime_singularity() {
        let eqs = vec![
            (
                BTreeMap::from([(10, rat(1, 2)), (20, rat(1, 3))]),
                rat(5, 6),
            ),
            (
                BTreeMap::from([(10, rat(3, 4)), (20, rat(-1, 2))]),
                rat(1, 4),
            ),
        ];
        // Even with Steps(0), DixonPolicy::AlwaysFirst reconstructs exact solution with 0 Markowitz ops.
        let solved = linear::solve_rational_with(
            eqs.clone(),
            linear::DixonPolicy::AlwaysFirst,
            linear::Limit::Steps(0),
            None,
        )
        .unwrap();
        assert_eq!(solved.markowitz_ops, 0);
        assert_eq!(solved.solution.get(&10), Some(&rat(1, 1)));
        assert_eq!(solved.solution.get(&20), Some(&rat(1, 1)));

        let scaled = linear::solve_rational_scaled_with(
            eqs,
            linear::DixonPolicy::AlwaysFirst,
            linear::Limit::Steps(0),
            None,
        )
        .unwrap();
        assert_eq!(scaled.markowitz_ops, 0);
        assert_eq!(scaled.solution.0.get(&10), Some(&BigInt::from(1)));
        assert_eq!(scaled.solution.0.get(&20), Some(&BigInt::from(1)));
        assert_eq!(scaled.solution.1, BigInt::from(1));

        // Dual-prime singular system falls back to step-limited Markowitz cleanly.
        let p1 = BigInt::from(dixon::PRIME);
        let p2 = BigInt::from(dixon::SECONDARY_PRIME);
        let both_eqs = vec![
            (
                BTreeMap::from([(0, BigRational::from_integer(p1.clone()))]),
                rat(3, 1),
            ),
            (
                BTreeMap::from([(0, rat(1, 1)), (1, BigRational::from_integer(p2.clone()))]),
                rat(2, 1),
            ),
        ];
        assert_eq!(
            linear::solve_rational_scaled_with(
                both_eqs.clone(),
                linear::DixonPolicy::AlwaysFirst,
                linear::Limit::Steps(1),
                None,
            ),
            None
        );
        let fallback = linear::solve_rational_scaled_with(
            both_eqs,
            linear::DixonPolicy::AlwaysFirst,
            linear::Limit::Steps(1_000),
            None,
        )
        .unwrap();
        assert!(fallback.markowitz_ops > 0);
        let (nums, den) = fallback.solution;
        assert_eq!(
            BigRational::new(nums.get(&0).unwrap().clone(), den.clone()),
            BigRational::new(BigInt::from(3), p1.clone())
        );
        assert_eq!(
            BigRational::new(nums.get(&1).unwrap().clone(), den),
            BigRational::new(&p1 * 2_i64 - 3_i64, &p1 * &p2)
        );
    }

    proptest! {
        #[test]
        fn linear_solvers_satisfy_equations_across_dixon_and_markowitz(
            a00 in -100_i64..100,
            a01 in -100_i64..100,
            a10 in -100_i64..100,
            a11 in -100_i64..100,
            b0 in -100_i64..100,
            b1 in -100_i64..100,
            d0 in 1_i64..20,
            d1 in 1_i64..20,
        ) {
            let det = i128::from(a00) * i128::from(a11) - i128::from(a01) * i128::from(a10);
            let rows = vec![vec![(0_u32, a00), (1, a01)], vec![(0, a10), (1, a11)]];
            let rhs = vec![BigInt::from(b0), BigInt::from(b1)];

            let res_i64 = linear::solve_i64_scaled(2, &rows, &rhs, linear::Limit::Unlimited, None);
            if det == 0 {
                prop_assert_eq!(res_i64, None);
            } else {
                let (nums, den) = res_i64.unwrap().solution;
                let x = rational::Rational::to_rationals(&nums, &den);
                let x0 = x.first().unwrap();
                let x1 = x.get(1).unwrap();
                prop_assert_eq!(x0 * rat(a00, 1) + x1 * rat(a01, 1), rat(b0, 1));
                prop_assert_eq!(x0 * rat(a10, 1) + x1 * rat(a11, 1), rat(b1, 1));

                let rat_eqs = vec![
                    (
                        BTreeMap::from([(0, rat(a00, d0)), (1, rat(a01, d0))]),
                        rat(b0, d0),
                    ),
                    (
                        BTreeMap::from([(0, rat(a10, d1)), (1, rat(a11, d1))]),
                        rat(b1, d1),
                    ),
                ];
                let rat_res =
                    linear::solve_rational(rat_eqs.clone(), linear::Limit::Unlimited, None).unwrap();
                prop_assert_eq!(rat_res.solution.get(&0), Some(x0));
                prop_assert_eq!(rat_res.solution.get(&1), Some(x1));

                let scaled_res =
                    linear::solve_rational_scaled(rat_eqs, linear::Limit::Steps(10_000), None)
                        .unwrap();
                let (s_nums, s_den) = scaled_res.solution;
                prop_assert_eq!(
                    BigRational::new(s_nums.get(&0).unwrap().clone(), s_den.clone()),
                    x0.clone()
                );
                prop_assert_eq!(
                    BigRational::new(s_nums.get(&1).unwrap().clone(), s_den),
                    x1.clone()
                );
            }
        }
    }

    #[test]
    fn solve_i64_and_bigint_scaled_with_match_rational_across_size_ladder() {
        for n in [2_usize, 8, 32] {
            let mut i64_rows = Vec::with_capacity(n);
            let mut big_rows = Vec::with_capacity(n);
            let mut rhs = Vec::with_capacity(n);
            let mut rat_eqs = Vec::with_capacity(n);
            for r in 0..n {
                let diag = i64::try_from((r % 5) + 3).unwrap();
                let mut i64_row = vec![(u32::try_from(r).unwrap(), diag)];
                let mut big_row = vec![(r, BigInt::from(diag))];
                let mut rat_map = BTreeMap::from([(r, rat(diag, 1))]);
                if r + 1 < n {
                    i64_row.push((u32::try_from(r + 1).unwrap(), -1));
                    big_row.push((r + 1, BigInt::from(-1_i64)));
                    rat_map.insert(r + 1, rat(-1, 1));
                }
                let b_val = i64::try_from((r * 7 + 5) % 19 + 1).unwrap();
                i64_rows.push(i64_row);
                big_rows.push(big_row);
                rhs.push(BigInt::from(b_val));
                rat_eqs.push((rat_map, rat(b_val, 1)));
            }

            let rat_sol = linear::solve_rational_scaled_with(
                rat_eqs,
                linear::DixonPolicy::AlwaysFirst,
                linear::Limit::Steps(20_000),
                None,
            )
            .unwrap()
            .solution;
            let expected: Vec<BigRational> = (0..n)
                .map(|c| {
                    BigRational::new(
                        rat_sol.0.get(&c).cloned().unwrap_or_default(),
                        rat_sol.1.clone(),
                    )
                })
                .collect();

            for (dixon, limit) in [
                (
                    linear::DixonPolicy::AlwaysFirst,
                    linear::Limit::Steps(20_000),
                ),
                (linear::DixonPolicy::UnlimitedOnly, linear::Limit::Unlimited),
            ] {
                let s64 = linear::solve_i64_scaled_with(n, &i64_rows, &rhs, dixon, limit, None)
                    .unwrap()
                    .solution;
                let sbig = linear::solve_bigint_scaled_with(n, &big_rows, &rhs, dixon, limit, None)
                    .unwrap()
                    .solution;
                assert_eq!(s64, sbig, "n={n}, dixon={dixon:?}");
                assert_eq!(
                    rational::Rational::to_rationals(&s64.0, &s64.1),
                    expected,
                    "n={n}, dixon={dixon:?}"
                );
            }
        }
    }
}
