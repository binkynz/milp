//! Shared exact incumbent verification, LP continuous completion, and
//! deterministic coordinate rounding helpers.
//!
//! Ensures every heuristic candidate satisfies exact column domains,
//! integrality, linear rows, indicators, and cardinalities in arbitrary-precision
//! exact arithmetic before entering the incumbent pool.

use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;

use milp_core::{check, clock, domain, problem, space};
use milp_exact::number;

use crate::kernel::{model, propagation, structure, trail};
use crate::lp_bridge::{basis, completion, session, verify as lp_verify};
use crate::{heur, policy};

/// Exact fallback finite clamp for unbounded integer seed construction (`-10^9`).
pub const FREE_SEED_LOWER: i64 = -1_000_000_000;
/// Exact fallback finite clamp for unbounded integer seed construction (`10^9`).
pub const FREE_SEED_UPPER: i64 = 1_000_000_000;

/// Returns `true` when `km` contains at least one continuous column.
#[must_use]
pub const fn has_continuous_columns(km: &model::Model) -> bool {
    km.has_continuous_columns()
}

const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a
}

fn push_int_term(int_acc: &mut i128, big_int_acc: &mut Option<BigInt>, a: i128, b: i128) {
    if big_int_acc.is_none()
        && let Some(prod) = a.checked_mul(b)
        && let Some(sum) = int_acc.checked_add(prod)
    {
        *int_acc = sum;
        return;
    }
    let acc = big_int_acc.get_or_insert_with(|| {
        let base = *int_acc;
        *int_acc = 0;
        BigInt::from(base)
    });
    *acc += BigInt::from(a) * BigInt::from(b);
}

fn try_merge_ratio_i128(
    common_num: &mut i128,
    common_den: &mut i128,
    num: i128,
    den: i128,
) -> bool {
    if den <= 0 || *common_den <= 0 {
        return false;
    }
    if den == *common_den {
        if let Some(sum) = common_num.checked_add(num) {
            *common_num = sum;
            return true;
        }
        return false;
    }
    let g = gcd_u128((*common_den).unsigned_abs(), den.unsigned_abs());
    let Ok(g_i) = i128::try_from(g) else {
        return false;
    };
    let left_scale = den / g_i;
    let right_scale = *common_den / g_i;
    if let Some(new_den) = common_den.checked_mul(left_scale)
        && let Some(left) = common_num.checked_mul(left_scale)
        && let Some(right) = num.checked_mul(right_scale)
        && let Some(sum) = left.checked_add(right)
    {
        *common_num = sum;
        *common_den = new_den;
        return true;
    }
    false
}

/// Evaluates the exact [`number::Rational`] value of objective level `level_slot`
/// at `values`, accelerating zero, integer, and common-denominator `i128` terms and
/// summing remaining arbitrary-precision rationals via a balanced pairwise tree.
#[must_use]
pub fn evaluate_level_objective_exact(
    km: &model::Model,
    level_slot: usize,
    values: &[number::Rational],
) -> number::Rational {
    let Some(spec) = km.levels().get(level_slot) else {
        return number::Rational::zero();
    };

    let mut int_acc = spec.offset;
    let mut big_int_acc: Option<BigInt> = None;
    let mut common_num: i128 = 0;
    let mut common_den: i128 = 1;
    let mut frac_terms: Vec<BigRational> = Vec::new();

    for term in km.level_terms(level_slot) {
        if term.coeff == 0 {
            continue;
        }
        let Some(val) = values.get(term.column.slot()) else {
            continue;
        };
        if val.is_zero() {
            continue;
        }
        if let Some(iv) = val.as_i128() {
            push_int_term(&mut int_acc, &mut big_int_acc, i128::from(term.coeff), iv);
        } else if let Some((num, den)) = val.as_ratio_i128() {
            let g = gcd_u128(u128::from(term.coeff.unsigned_abs()), den.unsigned_abs());
            let g_i = i128::try_from(g).unwrap_or(1).max(1);
            let c_red = i128::from(term.coeff) / g_i;
            let d_red = den / g_i;
            if d_red == 1 {
                push_int_term(&mut int_acc, &mut big_int_acc, c_red, num);
            } else if let Some(scaled_num) = c_red.checked_mul(num)
                && try_merge_ratio_i128(&mut common_num, &mut common_den, scaled_num, d_red)
            {
            } else {
                frac_terms.push(BigRational::new(
                    BigInt::from(c_red) * BigInt::from(num),
                    BigInt::from(d_red),
                ));
            }
        } else {
            frac_terms.push(val.to_big_rational() * BigInt::from(term.coeff));
        }
    }

    if big_int_acc.is_none() && common_num == 0 && frac_terms.is_empty() {
        return number::Rational::from(int_acc);
    }
    if big_int_acc.is_none()
        && frac_terms.is_empty()
        && let Some(scaled) = int_acc.checked_mul(common_den)
        && let Some(total_num) = scaled.checked_add(common_num)
        && let Ok(exact) = number::Rational::new(total_num, common_den)
    {
        return exact;
    }

    if common_num != 0 {
        frac_terms.push(BigRational::new(
            BigInt::from(common_num),
            BigInt::from(common_den),
        ));
    }
    while frac_terms.len() > 1 {
        let mut next = Vec::with_capacity(frac_terms.len().div_ceil(2));
        let mut iter = frac_terms.into_iter();
        while let Some(left) = iter.next() {
            if let Some(right) = iter.next() {
                next.push(left + right);
            } else {
                next.push(left);
            }
        }
        frac_terms = next;
    }

    let mut total = frac_terms
        .into_iter()
        .next()
        .unwrap_or_else(BigRational::zero);
    if int_acc != 0 {
        total += BigRational::from_integer(BigInt::from(int_acc));
    }
    if let Some(big) = big_int_acc {
        total += BigRational::from_integer(big);
    }

    number::Rational::from_big(total)
}

/// Evaluates exact objective values across all canonical lexicographic levels of `km`.
#[must_use]
pub fn evaluate_all_objectives(
    km: &model::Model,
    values: &[number::Rational],
) -> Vec<number::Rational> {
    (0..km.levels().len())
        .map(|slot| evaluate_level_objective_exact(km, slot, values))
        .collect()
}

/// Extracts dense objective linear coefficients for `level_slot` as `i64`.
#[must_use]
pub fn objective_coeffs_i64_at(km: &model::Model, level_slot: usize) -> Vec<i64> {
    let mut coeffs = vec![0_i64; km.num_cols()];
    if level_slot >= km.levels().len() {
        return coeffs;
    }

    for term in km.level_terms(level_slot) {
        if let Some(slot) = coeffs.get_mut(term.column.slot()) {
            *slot = slot.saturating_add(term.coeff);
        }
    }

    coeffs
}

/// Extracts dense primary-level (`level 0`) linear objective coefficients as `i64`.
#[must_use]
pub fn objective_coeffs_i64(km: &model::Model) -> Vec<i64> {
    objective_coeffs_i64_at(km, 0)
}

/// Extracts dense objective linear coefficients for `level_slot` as `f64`.
#[must_use]
pub fn objective_coeffs_f64_at(km: &model::Model, level_slot: usize) -> Vec<f64> {
    let mut coeffs = vec![0.0_f64; km.num_cols()];
    if level_slot >= km.levels().len() {
        return coeffs;
    }

    for term in km.level_terms(level_slot) {
        if let Some(slot) = coeffs.get_mut(term.column.slot()) {
            *slot += term.coeff as f64;
        }
    }

    coeffs
}

/// Extracts dense primary-level (`level 0`) linear objective coefficients as `f64`.
#[must_use]
pub fn objective_coeffs_f64(km: &model::Model) -> Vec<f64> {
    objective_coeffs_f64_at(km, 0)
}

/// Extracts dense relaxed iterate vector in canonical column order, falling
/// back to finite column midpoints/zeros when `relaxation` is `None`.
#[must_use]
pub fn relaxation_values(km: &model::Model, relaxation: Option<&space::Relaxed>) -> Vec<f64> {
    km.columns()
        .iter()
        .map(|spec| {
            if let Some(rel) = relaxation
                && let Some(val) = rel.value(spec.id)
                && val.is_finite()
            {
                return val;
            }

            seed_f64_in_box(spec.lower, spec.upper)
        })
        .collect()
}

fn seed_f64_in_box(lower: domain::Endpoint, upper: domain::Endpoint) -> f64 {
    match (lower.finite(), upper.finite()) {
        (Some(lo), Some(hi)) => {
            if lo <= 0 && hi >= 0 {
                0.0
            } else if lo > 0 {
                lo as f64
            } else {
                hi as f64
            }
        }
        (Some(lo), None) => {
            if lo <= 0 {
                0.0
            } else {
                lo as f64
            }
        }
        (None, Some(hi)) => {
            if hi >= 0 {
                0.0
            } else {
                hi as f64
            }
        }
        (None, None) => 0.0,
    }
}

/// Clamps `val` strictly into finite/unbounded `[lower, upper]` endpoints.
#[must_use]
pub fn clamp_i64_to_box(lower: domain::Endpoint, upper: domain::Endpoint, val: i64) -> i64 {
    let lo_clamped = match lower.finite() {
        Some(lo) => val.max(lo),
        None => val,
    };

    match upper.finite() {
        Some(hi) => lo_clamped.min(hi),
        None => lo_clamped,
    }
}

/// Returns `true` when integer `val` lies inside `[lower, upper]`.
#[must_use]
pub fn in_endpoint_box_i64(lower: domain::Endpoint, upper: domain::Endpoint, val: i64) -> bool {
    let ge_lo = match lower.finite() {
        Some(lo) => val >= lo,
        None => true,
    };
    let le_hi = match upper.finite() {
        Some(hi) => val <= hi,
        None => true,
    };

    ge_lo && le_hi
}

/// Converts a [`trail::ColBox`] into conservative integer search bounds `(lo, hi)`.
#[must_use]
pub fn box_bounds_i64(cbox: &trail::ColBox) -> (i64, i64) {
    let lo = cbox.lower.finite().unwrap_or(FREE_SEED_LOWER);
    let hi = cbox.upper.finite().unwrap_or(FREE_SEED_UPPER);

    (lo, hi.max(lo))
}

/// Converts a [`model::ColumnSpec`] into conservative integer search bounds `(lo, hi)`.
#[must_use]
pub fn col_bounds_i64(spec: &model::ColumnSpec) -> (i64, i64) {
    let lo = spec.lower.finite().unwrap_or(FREE_SEED_LOWER);
    let hi = spec.upper.finite().unwrap_or(FREE_SEED_UPPER);

    (lo, hi.max(lo))
}

/// Rounds floating-point `val` to the nearest integer inside `[lower, upper]`.
#[must_use]
pub fn round_f64_in_box(lower: domain::Endpoint, upper: domain::Endpoint, val: f64) -> i64 {
    let safe_f64 = if val.is_finite() { val } else { 0.0 };
    let rounded = safe_f64.round();
    let clamped_hi = match upper.finite() {
        Some(hi) => rounded.min(hi as f64),
        None => rounded,
    };
    let clamped = match lower.finite() {
        Some(lo) => clamped_hi.max(lo as f64),
        None => clamped_hi,
    };

    let as_i64 = if clamped >= (i64::MAX as f64) {
        i64::MAX
    } else if clamped <= (i64::MIN as f64) {
        i64::MIN
    } else {
        clamped as i64
    };

    clamp_i64_to_box(lower, upper, as_i64)
}

/// Picks an initial integral coordinate inside `[cbox.lower, cbox.upper]` preferring
/// zero, then lock-safer direction, then cost-improving finite bound.
#[must_use]
pub fn initial_integer_seed_in_box(
    cbox: &trail::ColBox,
    obj_coeff: i64,
    locks: structure::LockCounts,
) -> i64 {
    match (cbox.lower.finite(), cbox.upper.finite()) {
        (Some(lo), Some(hi)) => {
            if (locks.up < locks.down && obj_coeff <= 0) || obj_coeff < 0 {
                hi
            } else if (locks.down < locks.up && obj_coeff >= 0) || obj_coeff > 0 {
                lo
            } else if lo <= 0 && hi >= 0 {
                0
            } else if lo > 0 {
                lo
            } else {
                hi
            }
        }
        (Some(lo), None) => {
            if lo <= 0 && obj_coeff >= 0 {
                0
            } else {
                lo
            }
        }
        (None, Some(hi)) => {
            if hi >= 0 && obj_coeff <= 0 {
                0
            } else {
                hi
            }
        }
        (None, None) => 0,
    }
}

/// Incrementally applies newly recorded column tightenings from `trail` onto `lp`.
pub fn sync_trail_into_lp(
    trail_state: &trail::Trail,
    synced_len: &mut usize,
    lp: &mut session::LpSession,
) -> Result<(), heur::HeurError> {
    let entries = trail_state.entries();
    let start = (*synced_len).min(entries.len());
    for entry in entries.get(start..).unwrap_or(&[]) {
        let _ = lp.tighten_column(entry.column, entry.side, entry.applied)?;
    }
    *synced_len = entries.len();

    Ok(())
}

fn big_range_contains(range: domain::Range, value: &BigRational) -> bool {
    let (lo, hi) = range.bounds();
    if let Some(l) = lo
        && value < &BigRational::from_integer(BigInt::from(l))
    {
        return false;
    }
    if let Some(u) = hi
        && value > &BigRational::from_integer(BigInt::from(u))
    {
        return false;
    }

    true
}

fn verify_indicators_and_cardinalities_exact(
    km: &model::Model,
    values: &[number::Rational],
    clock: &mut clock::DetClock,
) -> bool {
    let flush_scan = |clock: &mut clock::DetClock, ops: usize| {
        if ops > 0 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
            );
        }
    };
    let mut scan_ops = 0_usize;
    for (slot, ind) in km.indicators().iter().enumerate() {
        let ind_terms = km.indicator_terms(slot);
        scan_ops = scan_ops.saturating_add(ind_terms.len().max(1));
        let Some(lit_val) = values.get(ind.literal.slot()) else {
            flush_scan(clock, scan_ops);
            return false;
        };
        let active_target = ind.active_on.value();
        let lit_active = lit_val.as_i128() == Some(i128::from(active_target));
        let lit_inactive = lit_val.as_i128() == Some(i128::from(ind.active_on.other().value()));
        if !lit_active && !lit_inactive {
            flush_scan(clock, scan_ops);
            return false;
        }

        let mut act = BigRational::zero();
        for term in ind_terms {
            let Some(val) = values.get(term.column.slot()) else {
                flush_scan(clock, scan_ops);
                return false;
            };
            act += val.to_big_rational() * BigInt::from(term.coeff);
        }
        let payload_holds = big_range_contains(ind.range, &act);

        let holds = match ind.mode {
            problem::constraint::IndicatorMode::If => !lit_active || payload_holds,
            problem::constraint::IndicatorMode::OnlyIf => !payload_holds || lit_active,
            problem::constraint::IndicatorMode::Iff => lit_active == payload_holds,
            _ => false,
        };
        if !holds {
            flush_scan(clock, scan_ops);
            return false;
        }
    }

    for (slot, card) in km.cardinalities().iter().enumerate() {
        let cols_slice = km.cardinality_columns(slot);
        scan_ops = scan_ops.saturating_add(cols_slice.len().max(1));
        let mut ones: i128 = 0;
        for col in cols_slice {
            let Some(val) = values.get(col.slot()) else {
                flush_scan(clock, scan_ops);
                return false;
            };
            let Some(int_v) = val.as_i128() else {
                flush_scan(clock, scan_ops);
                return false;
            };
            if int_v != 0 && int_v != 1 {
                flush_scan(clock, scan_ops);
                return false;
            }
            ones = ones.saturating_add(int_v);
        }
        let rhs = i128::from(card.rhs);
        let holds = match card.sense {
            problem::constraint::CardinalitySense::AtMost => ones <= rhs,
            problem::constraint::CardinalitySense::AtLeast => ones >= rhs,
            problem::constraint::CardinalitySense::Equal => ones == rhs,
        };
        if !holds {
            flush_scan(clock, scan_ops);
            return false;
        }
    }
    flush_scan(clock, scan_ops);

    true
}

/// Verifies `values` against every column bound, integrality rule, linear
/// constraint, indicator implication, cardinality limit, and optional canonical
/// [`problem::Problem`] via [`check::check_problem`] before constructing a
/// [`heur::PrimalCandidate`].
pub fn verify_rational_candidate(
    km: &model::Model,
    problem_ref: Option<&problem::Problem>,
    values: Vec<number::Rational>,
    source: heur::CandidateSource,
    rule: Option<heur::RuleFamily>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    verify_rational_candidate_at(
        km,
        problem_ref,
        values,
        CompletionTarget::new(source, rule, false, 0),
        clock,
    )
}

pub(crate) fn verify_rational_candidate_at(
    km: &model::Model,
    problem_ref: Option<&problem::Problem>,
    values: Vec<number::Rational>,
    target: CompletionTarget,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if values.len() != km.num_cols() {
        return Ok(None);
    }

    for (col_slot, spec) in km.columns().iter().enumerate() {
        let Some(val) = values.get(col_slot) else {
            return Ok(None);
        };
        if spec.integrality == problem::column::Integrality::Integer && !val.is_integer() {
            return Ok(None);
        }
        let br = val.to_big_rational();
        if let Some(lo) = spec.lower.finite()
            && br < BigRational::from_integer(BigInt::from(lo))
        {
            return Ok(None);
        }
        if let Some(hi) = spec.upper.finite()
            && br > BigRational::from_integer(BigInt::from(hi))
        {
            return Ok(None);
        }
    }

    match lp_verify::verify_exact_rational_candidate(km, &values, clock) {
        Ok(()) => {}
        Err(lp_verify::VerifyError::RationalCandidateInvalid) => return Ok(None),
        Err(other) => return Err(heur::HeurError::from(other)),
    }

    if !verify_indicators_and_cardinalities_exact(km, &values, clock) {
        return Ok(None);
    }

    if let Some(prob) = problem_ref
        && check::check_problem(prob, &values, check::CheckMode::Integral).is_err()
    {
        return Ok(None);
    }

    let objective = evaluate_level_objective_exact(km, target.active_slot, &values);

    Ok(Some(heur::PrimalCandidate {
        values,
        objective,
        source: target.source,
        rule: target.rule,
    }))
}

/// Verifies an all-integer `i64` coordinate vector directly against `km`.
pub fn verify_integer_values(
    km: &model::Model,
    vals: &[i64],
    source: heur::CandidateSource,
    rule: Option<heur::RuleFamily>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    verify_integer_values_at(km, vals, 0, source, rule, clock)
}

pub(crate) fn verify_integer_values_at(
    km: &model::Model,
    vals: &[i64],
    active_slot: usize,
    source: heur::CandidateSource,
    rule: Option<heur::RuleFamily>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if vals.len() != km.num_cols() || has_continuous_columns(km) {
        return Ok(None);
    }

    let rationals: Vec<number::Rational> =
        vals.iter().copied().map(number::Rational::from).collect();

    verify_rational_candidate_at(
        km,
        None,
        rationals,
        CompletionTarget::new(source, rule, false, active_slot),
        clock,
    )
}

/// Exactly verifies the full `i64` point `vals` (continuous columns included). A metered
/// integer screen that stops at the first violation runs first, so rejecting a point costs
/// at most one scan rather than a rational certification.
pub(crate) fn verify_full_i64_point_at(
    km: &model::Model,
    vals: &[i64],
    target: CompletionTarget,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if vals.len() != km.num_cols()
        || count_violations_inner(km, vals, RowScope::FullPoint, true, clock) != Some(0)
    {
        return Ok(None);
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(vals.len().div_ceil(8).max(1)).unwrap_or(u64::MAX),
    );
    let rationals: Vec<number::Rational> =
        vals.iter().copied().map(number::Rational::from).collect();

    verify_rational_candidate_at(km, None, rationals, target, clock)
}

/// Evaluates in `O(nnz_int_rows)` metered incrementally on `clock` whether all
/// integer column bounds, pure-integer linear rows, native cardinalities, and
/// integer-only indicators hold at `vals`. Returns `false` if `clock` expires
/// mid-scan or any constraint fails.
///
/// Mixed integer-plus-continuous rows (such as epigraph constraints) and
/// indicators with continuous payload columns are skipped so feasible integer
/// assignments proceed to continuous LP completion.
#[must_use]
pub fn pure_integer_rows_satisfied(
    km: &model::Model,
    vals: &[i64],
    clock: &mut clock::DetClock,
) -> bool {
    count_violations_inner(km, vals, RowScope::IntegerOnly, true, clock) == Some(0)
}

/// Counts exact integer-only constraint violations on `vals`, returning `None`
/// if `clock.is_frame_expired()` triggers mid-scan.
#[must_use]
pub(crate) fn count_pure_int_violations_metered(
    km: &model::Model,
    vals: &[i64],
    clock: &mut clock::DetClock,
) -> Option<usize> {
    count_violations_inner(km, vals, RowScope::IntegerOnly, false, clock)
}

fn flush_scan_ops(scan_ops: &mut usize, clock: &mut clock::DetClock) {
    if *scan_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from((*scan_ops).div_ceil(8).max(1)).unwrap_or(1),
        );
        *scan_ops = 0;
    }
}

/// Constraints evaluated by [`count_violations_inner`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum RowScope {
    /// Integer column bounds and constraints over integer columns only.
    IntegerOnly,
    /// Every column bound and every constraint, continuous columns at their `i64` values.
    FullPoint,
}

fn count_violations_inner(
    km: &model::Model,
    vals: &[i64],
    scope: RowScope,
    stop_on_first: bool,
    clock: &mut clock::DetClock,
) -> Option<usize> {
    let in_scope = |c: &model::ColumnSpec| {
        scope == RowScope::FullPoint || c.integrality == problem::column::Integrality::Integer
    };
    let cols = km.columns();
    if vals.len() != cols.len() {
        return None;
    }

    let mut violations = 0_usize;
    let mut scan_ops = 0_usize;

    if stop_on_first {
        for (spec, &val) in cols.iter().zip(vals.iter()) {
            if clock.is_frame_expired() {
                flush_scan_ops(&mut scan_ops, clock);
                return None;
            }
            scan_ops = scan_ops.saturating_add(1);
            if in_scope(spec) && !in_endpoint_box_i64(spec.lower, spec.upper, val) {
                flush_scan_ops(&mut scan_ops, clock);
                return Some(1);
            }
            if scan_ops >= 64 {
                flush_scan_ops(&mut scan_ops, clock);
            }
        }
    }

    for (r, row) in km.linear_rows().iter().enumerate() {
        if clock.is_frame_expired() {
            flush_scan_ops(&mut scan_ops, clock);
            return None;
        }
        let terms = km.linear_terms(r);
        scan_ops = scan_ops.saturating_add(terms.len().max(1));
        if scan_ops >= 64 {
            flush_scan_ops(&mut scan_ops, clock);
        }
        let all_int = terms
            .iter()
            .all(|t| t.coeff == 0 || cols.get(t.column.slot()).is_some_and(in_scope));
        if !all_int {
            continue;
        }
        let mut act = Some(0_i128);
        for term in terms {
            let v = vals.get(term.column.slot()).copied().unwrap_or(0);
            if v != 0 && term.coeff != 0 {
                act = act.and_then(|a| {
                    i128::from(term.coeff)
                        .checked_mul(i128::from(v))
                        .and_then(|p| a.checked_add(p))
                });
                if act.is_none() {
                    break;
                }
            }
        }
        let ok = match act {
            Some(a) => row.range.contains(a),
            None => {
                let mut big_act = BigInt::zero();
                for term in terms {
                    let v = vals.get(term.column.slot()).copied().unwrap_or(0);
                    if v != 0 && term.coeff != 0 {
                        big_act += BigInt::from(term.coeff) * BigInt::from(v);
                    }
                }
                let (lo, hi) = row.range.bounds();
                lo.is_none_or(|l| big_act >= BigInt::from(l))
                    && hi.is_none_or(|h| big_act <= BigInt::from(h))
            }
        };
        if !ok {
            violations = violations.saturating_add(1);
            if stop_on_first {
                flush_scan_ops(&mut scan_ops, clock);
                return Some(violations);
            }
        }
    }

    for (slot_idx, card) in km.cardinalities().iter().enumerate() {
        if clock.is_frame_expired() {
            flush_scan_ops(&mut scan_ops, clock);
            return None;
        }
        let members = km.cardinality_columns(slot_idx);
        scan_ops = scan_ops.saturating_add(members.len().max(1));
        if scan_ops >= 64 {
            flush_scan_ops(&mut scan_ops, clock);
        }
        let mut ones = 0_i128;
        let mut invalid_bin = false;
        for c in members {
            let v = vals.get(c.slot()).copied().unwrap_or(0);
            if stop_on_first && v != 0 && v != 1 {
                invalid_bin = true;
                break;
            }
            ones = ones.saturating_add(i128::from(v));
        }
        let rhs = i128::from(card.rhs);
        let ok = !invalid_bin
            && match card.sense {
                problem::constraint::CardinalitySense::AtMost => ones <= rhs,
                problem::constraint::CardinalitySense::AtLeast => ones >= rhs,
                problem::constraint::CardinalitySense::Equal => ones == rhs,
            };
        if !ok {
            violations = violations.saturating_add(1);
            if stop_on_first {
                flush_scan_ops(&mut scan_ops, clock);
                return Some(violations);
            }
        }
    }

    for (slot_idx, ind) in km.indicators().iter().enumerate() {
        if clock.is_frame_expired() {
            flush_scan_ops(&mut scan_ops, clock);
            return None;
        }
        let terms = km.indicator_terms(slot_idx);
        scan_ops = scan_ops.saturating_add(terms.len().max(1));
        if scan_ops >= 64 {
            flush_scan_ops(&mut scan_ops, clock);
        }
        let lit_is_int = cols.get(ind.literal.slot()).is_some_and(in_scope);
        let all_int = lit_is_int
            && terms
                .iter()
                .all(|t| t.coeff == 0 || cols.get(t.column.slot()).is_some_and(in_scope));
        if !all_int {
            continue;
        }
        let lit_v = vals.get(ind.literal.slot()).copied().unwrap_or(0);
        if stop_on_first && lit_v != 0 && lit_v != 1 {
            flush_scan_ops(&mut scan_ops, clock);
            return Some(violations.saturating_add(1));
        }
        let lit_active = ind.active_on.matches_i64(lit_v);
        let mut act = Some(0_i128);
        for term in terms {
            let v = vals.get(term.column.slot()).copied().unwrap_or(0);
            if v != 0 && term.coeff != 0 {
                act = act.and_then(|a| {
                    i128::from(term.coeff)
                        .checked_mul(i128::from(v))
                        .and_then(|p| a.checked_add(p))
                });
                if act.is_none() {
                    break;
                }
            }
        }
        let payload_holds = match act {
            Some(a) => ind.range.contains(a),
            None => {
                let mut big_act = BigInt::zero();
                for term in terms {
                    let v = vals.get(term.column.slot()).copied().unwrap_or(0);
                    if v != 0 && term.coeff != 0 {
                        big_act += BigInt::from(term.coeff) * BigInt::from(v);
                    }
                }
                let (lo, hi) = ind.range.bounds();
                lo.is_none_or(|l| big_act >= BigInt::from(l))
                    && hi.is_none_or(|h| big_act <= BigInt::from(h))
            }
        };
        let holds = match ind.mode {
            problem::constraint::IndicatorMode::If => !lit_active || payload_holds,
            problem::constraint::IndicatorMode::OnlyIf => !payload_holds || lit_active,
            problem::constraint::IndicatorMode::Iff => lit_active == payload_holds,
            _ => false,
        };
        if !holds {
            violations = violations.saturating_add(1);
            if stop_on_first {
                flush_scan_ops(&mut scan_ops, clock);
                return Some(violations);
            }
        }
    }

    flush_scan_ops(&mut scan_ops, clock);

    Some(violations)
}

/// Deterministic FNV-style hash over all integer column coordinates of `km`.
#[must_use]
pub(crate) fn hash_int_columns(km: &model::Model, vals: &[i64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for (idx, (spec, &v)) in km.columns().iter().zip(vals.iter()).enumerate() {
        if spec.integrality == problem::column::Integrality::Integer {
            h ^= (v as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h = h.rotate_left(13) ^ u64::try_from(idx).unwrap_or(0);
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    }

    h
}

fn completion_budgets(
    km: &model::Model,
    lp_policy: &policy::LpBridgePolicy,
    work_cap_override_sub: Option<u64>,
) -> (clock::QuantizedCap, u32) {
    let default_work_cap = || {
        let nnz = u64::try_from(km.total_nnz().max(1)).unwrap_or(u64::MAX);
        let work_wu = nnz.saturating_mul(64).max(16_384);
        clock::QuantizedCap::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(work_wu))
    };
    let work_cap = work_cap_override_sub
        .map_or_else(default_work_cap, clock::QuantizedCap::from_sub_ticks)
        .min(lp_policy.node_work_cap.as_cap());
    let pivot_cap = u32::try_from(
        km.num_cols()
            .saturating_add(km.num_linear())
            .saturating_mul(16)
            .max(512),
    )
    .unwrap_or(u32::MAX)
    .min(lp_policy.max_node_pivots.get());

    (work_cap, pivot_cap)
}

/// Pure-integer-feasible coordinate skeleton awaiting continuous LP completion
/// inside a decoupled sibling clock frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PendingSkeleton {
    pub(crate) values: Vec<i64>,
    pub(crate) source: heur::CandidateSource,
    pub(crate) rule: Option<heur::RuleFamily>,
    pub(crate) active_slot: usize,
}

/// Outcome returned by heuristic runners supporting deferred continuous completion.
#[derive(Clone, Debug)]
pub(crate) enum RuleOutcome {
    Candidate(heur::PrimalCandidate),
    PendingSkeletons(Vec<PendingSkeleton>),
    None,
}

/// Target metadata and deferral switch for [`complete_or_defer_i64`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompletionTarget {
    pub(crate) source: heur::CandidateSource,
    pub(crate) rule: Option<heur::RuleFamily>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
    pub(crate) work_cap_override_sub_ticks: Option<u64>,
}

impl CompletionTarget {
    #[must_use]
    pub(crate) const fn new(
        source: heur::CandidateSource,
        rule: Option<heur::RuleFamily>,
        defer_completion: bool,
        active_slot: usize,
    ) -> Self {
        Self {
            source,
            rule,
            defer_completion,
            active_slot,
            work_cap_override_sub_ticks: None,
        }
    }

    #[must_use]
    pub(crate) const fn with_work_cap_sub_ticks(mut self, cap_sub_ticks: Option<u64>) -> Self {
        self.work_cap_override_sub_ticks = cap_sub_ticks;
        self
    }
}

/// Initializes a [`trail::Trail`] from `km`, tightening bounds from `local_boxes`
/// when supplied (returning `None` if local bounds cross).
#[must_use]
pub(crate) fn trail_from_model_and_boxes(
    km: &model::Model,
    local_boxes: Option<&[trail::ColBox]>,
) -> Option<trail::Trail> {
    let mut t = trail::Trail::from_model(km);
    if let Some(boxes) = local_boxes {
        for (spec, cbox) in km.columns().iter().zip(boxes.iter()) {
            if let Some(lo) = cbox.lower.finite()
                && t.propagate(
                    trail::Literal::lower(spec.id, lo),
                    trail::TrailReason::Decision,
                ) == Ok(trail::TightenOutcome::Conflict)
            {
                return None;
            }
            if let Some(hi) = cbox.upper.finite()
                && t.propagate(
                    trail::Literal::upper(spec.id, hi),
                    trail::TrailReason::Decision,
                ) == Ok(trail::TightenOutcome::Conflict)
            {
                return None;
            }
        }
    }

    Some(t)
}

/// Elements touched by [`trail_from_model_and_boxes`]: one per column for the dense
/// box/meta build in [`trail::Trail::from_model`], plus one per local-box side probed
/// through [`trail::Trail::propagate`]. Callers record it as Scan work right after the
/// build so the linear setup sweep is priced where it happens.
#[must_use]
pub(crate) fn trail_setup_ops(km: &model::Model, local_boxes: Option<&[trail::ColBox]>) -> u64 {
    let ncols = km.num_cols();
    let probed_sides = local_boxes.map_or(0, |boxes| boxes.len().min(ncols).saturating_mul(2));
    u64::try_from(ncols.saturating_add(probed_sides)).unwrap_or(u64::MAX)
}

/// Elements copied by a [`trail::Trail`] clone: the dense per-column box and metadata
/// tables plus every trail entry.
#[must_use]
pub(crate) fn trail_clone_ops(t: &trail::Trail) -> u64 {
    let elems = t
        .boxes()
        .len()
        .saturating_mul(2)
        .saturating_add(t.entries().len());
    u64::try_from(elems).unwrap_or(u64::MAX)
}

/// Returns the shared kernel model when the caller supplied one, otherwise deep-clones `km`
/// and charges the copy ([`model_clone_ops`]) as Scan work on `clock`.
pub(crate) fn shared_or_cloned_model(
    km: &model::Model,
    shared: Option<&Arc<model::Model>>,
    clock: &mut clock::DetClock,
) -> Arc<model::Model> {
    if let Some(shared) = shared {
        return Arc::clone(shared);
    }
    clock.record(clock::CounterFamily::Scan, model_clone_ops(km));

    Arc::new(km.clone())
}

/// Scan elements of the fixed setup a propagation-based rule pays before its first frame
/// check: the model copy when no shared model is available ([`model_clone_ops`]), the root
/// propagator build ([`propagation::Propagation::setup_ops_for`]), and the root trail build
/// ([`trail_setup_ops`]). Computed from model sizes alone, before any of it is built.
#[must_use]
pub(crate) fn propagation_setup_ops(
    km: &model::Model,
    shared: Option<&Arc<model::Model>>,
    local_boxes: Option<&[trail::ColBox]>,
) -> u64 {
    propagator_setup_ops(km, shared).saturating_add(trail_setup_ops(km, local_boxes))
}

/// Scan elements of the model copy (when no shared model is available) plus the root
/// propagator build, for rules whose trail is already built.
#[must_use]
pub(crate) fn propagator_setup_ops(km: &model::Model, shared: Option<&Arc<model::Model>>) -> u64 {
    let clone_ops = if shared.is_some() {
        0
    } else {
        model_clone_ops(km)
    };

    clone_ops.saturating_add(propagation::Propagation::setup_ops_for(km))
}

/// Sub-tick cap of the initial propagation a fixing rule runs on its base trail, priced as
/// Propagation work with the clock's own weights so the cap scales with the model and with
/// the propagation price.
///
/// One root sweep (`rows + cols + 2 * nnz` operations: every queued row and column dequeued,
/// every row term scanned, every incident activity updated once) is a lower bound only:
/// reaching the fixpoint requeues every row whose activity a tightening changed, and replaying
/// local boxes first applies every local bound change and propagates its consequences. Both
/// are bounded by the work of one fixing pass
/// ([`propagation::Propagation::fixing_pass_ops_for`]), in which every nonzero is updated,
/// requeued, dequeued, and rescanned a bounded number of times.
#[must_use]
pub(crate) fn initial_propagation_cap_sub_ticks(clock: &clock::DetClock, km: &model::Model) -> u64 {
    clock
        .weights()
        .charge_for(
            clock::CounterFamily::Propagation,
            propagation::Propagation::fixing_pass_ops_for(km),
        )
        .max(1)
}

/// Returns `true` when a fixed setup of `scan_ops` Scan elements, priced with the clock's own
/// weights, finishes strictly inside the active frame budget
/// ([`clock::DetClock::frame_budget_remaining_sub_ticks`]); always `true` outside any budget
/// frame.
///
/// A rule checks this before paying an `O(nnz)` setup so it declines (charging nothing)
/// instead of overshooting its deadline by the whole setup cost. The frame budget is
/// deterministic work and never reflects the global work limit, so declining is identical
/// under any limit.
#[must_use]
pub(crate) fn setup_fits_frame(clock: &clock::DetClock, scan_ops: u64) -> bool {
    clock.frame_budget_remaining_sub_ticks().is_none_or(|rem| {
        clock
            .weights()
            .charge_for(clock::CounterFamily::Scan, scan_ops)
            < rem
    })
}

/// Elements copied by a deep `model::Model` clone: every column spec, every linear row
/// descriptor, and every stored nonzero (linear, indicator, and cardinality terms).
#[must_use]
pub(crate) fn model_clone_ops(km: &model::Model) -> u64 {
    let elems = km
        .num_cols()
        .saturating_add(km.num_linear())
        .saturating_add(km.num_indicators())
        .saturating_add(km.num_cardinalities())
        .saturating_add(km.total_nnz());
    u64::try_from(elems).unwrap_or(u64::MAX)
}

/// Elements touched by [`objective_coeffs_f64_at`] / [`objective_coeffs_i64_at`]: the
/// dense `ncols` fill plus one scatter per objective term of `level_slot`.
#[must_use]
pub(crate) fn objective_coeffs_ops(km: &model::Model, level_slot: usize) -> u64 {
    let terms = km.level_terms(level_slot).len();
    u64::try_from(km.num_cols().saturating_add(terms)).unwrap_or(u64::MAX)
}

pub(crate) fn push_unique_skeleton(
    skeletons: &mut Vec<PendingSkeleton>,
    cand: PendingSkeleton,
    clock: &mut clock::DetClock,
) {
    let cmp_ops = skeletons.len().saturating_mul(cand.values.len().max(1));
    if cmp_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(cmp_ops.div_ceil(8).max(1)).unwrap_or(1),
        );
    }
    if !skeletons
        .iter()
        .any(|existing| existing.values == cand.values)
    {
        skeletons.push(cand);
    }
}

pub(crate) fn rank_skeletons_by_int_obj(
    km: &model::Model,
    active_slot: usize,
    skeletons: &mut [PendingSkeleton],
    clock: &mut clock::DetClock,
) {
    if skeletons.len() <= 1 || active_slot >= km.levels().len() {
        return;
    }
    let cols = km.columns();
    let terms = km.level_terms(active_slot);
    let rank_ops = skeletons.len().saturating_mul(terms.len().max(1));
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(rank_ops.div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut keyed: Vec<(BigInt, usize, PendingSkeleton)> = skeletons
        .iter()
        .cloned()
        .enumerate()
        .map(|(idx, skel)| {
            let mut int_obj = BigInt::zero();
            for term in terms {
                let c_slot = term.column.slot();
                if cols
                    .get(c_slot)
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
                    && let Some(&v) = skel.values.get(c_slot)
                    && v != 0
                    && term.coeff != 0
                {
                    int_obj += BigInt::from(term.coeff) * BigInt::from(v);
                }
            }
            (int_obj, idx, skel)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (dst, (_, _, skel)) in skeletons.iter_mut().zip(keyed) {
        *dst = skel;
    }
}

pub(crate) fn complete_or_defer_i64(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<RuleOutcome, heur::HeurError> {
    if vals.len() != km.num_cols() {
        return Ok(RuleOutcome::None);
    }
    if !pure_integer_rows_satisfied(km, vals, clock) {
        return Ok(RuleOutcome::None);
    }
    if !has_continuous_columns(km) {
        return Ok(
            match verify_integer_values_at(
                km,
                vals,
                target.active_slot,
                target.source,
                target.rule,
                clock,
            )? {
                Some(cand) => RuleOutcome::Candidate(cand),
                None => RuleOutcome::None,
            },
        );
    }
    if target.defer_completion {
        return Ok(RuleOutcome::PendingSkeletons(vec![PendingSkeleton {
            values: vals.to_vec(),
            source: target.source,
            rule: target.rule,
            active_slot: target.active_slot,
        }]));
    }

    Ok(
        match complete_and_verify_target(km, vals, lp_policy, target, cancel, clock)? {
            Some(cand) => RuleOutcome::Candidate(cand),
            None => RuleOutcome::None,
        },
    )
}

/// Inputs of one skeleton completion attempt.
pub(crate) struct SkeletonCompletionCtx<'a> {
    pub(crate) lp_policy: &'a policy::LpBridgePolicy,
    /// Caller's working LP, re-solved warm when present.
    pub(crate) live_lp: Option<&'a mut session::LpSession>,
    /// Basis an earlier expired attempt on this skeleton reached.
    pub(crate) warm: Option<&'a CompletionBasis>,
    pub(crate) work_cap: clock::QuantizedCap,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Work a [`complete_pending_skeleton`] attempt spends outside its re-solve, priced before it
/// starts: the fixing scans, and on `live_lp` the hold, a warm basis load and the restore.
pub(crate) fn completion_overhead_sub_ticks(
    km: &model::Model,
    live_lp: Option<&session::LpSession>,
    warm: Option<&CompletionBasis>,
    weights: clock::FamilyWeights,
) -> u64 {
    let ints = km.num_integer_cols();
    let scans = km
        .num_cols()
        .saturating_add(ints)
        .saturating_add(ints.saturating_mul(2));
    let scan_sub = weights.charge_for(
        clock::CounterFamily::Scan,
        u64::try_from(scans).unwrap_or(u64::MAX),
    );
    let lp_sub = match (live_lp, warm) {
        (Some(_), Some(CompletionBasis::Cold(_))) | (None, _) => 0,
        (Some(lp), None) => lp
            .hold_charge_sub_ticks(weights)
            .saturating_add(lp.restore_charge_sub_ticks(weights)),
        (Some(lp), Some(CompletionBasis::Working(_))) => lp
            .hold_charge_sub_ticks(weights)
            .saturating_mul(2)
            .saturating_add(lp.restore_charge_sub_ticks(weights)),
    };
    scan_sub.saturating_add(lp_sub)
}

/// Completes the continuous columns of a deferred integer skeleton.
///
/// With a live LP the integers are fixed on its trail and re-solved warm
/// ([`completion::complete_on_working_lp`]); the cold reduced completion runs without one or
/// when the warm vertex cannot be certified.
pub(crate) fn complete_pending_skeleton(
    km: &model::Model,
    skeleton: &PendingSkeleton,
    ctx: SkeletonCompletionCtx<'_>,
    clock: &mut clock::DetClock,
) -> Result<SkeletonCompletion, heur::HeurError> {
    let settled = |candidate| SkeletonCompletion {
        candidate,
        end: AttemptEnd::Settled,
        resume_basis: None,
    };
    if skeleton.values.len() != km.num_cols() {
        return Ok(settled(None));
    }
    if !has_continuous_columns(km) {
        return verify_integer_values_at(
            km,
            &skeleton.values,
            skeleton.active_slot,
            skeleton.source,
            skeleton.rule,
            clock,
        )
        .map(settled);
    }

    // The attempt frame holds the fixing scan too, so the grant bounds the whole attempt.
    let eff_work = ctx.work_cap;
    let cancel_flag = ctx.cancel.map(clock::CancelToken::as_atomic);
    let mut attempt = clock.push_frame(eff_work);
    let mut fixed = Vec::new();
    for (slot_idx, spec) in km.columns().iter().enumerate() {
        if spec.integrality == problem::column::Integrality::Integer
            && let Some(&val) = skeleton.values.get(slot_idx)
        {
            fixed.push((spec.id, val));
        }
    }

    // One op per column inspected plus one per fixing pushed.
    attempt.clock_mut().record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().saturating_add(fixed.len()).max(1)).unwrap_or(u64::MAX),
    );
    let mut resume_basis = None;
    let (working_warm, cold_warm) = match ctx.warm {
        Some(CompletionBasis::Working(state)) => (Some(state), None),
        Some(CompletionBasis::Cold(state)) => (None, Some(state)),
        None => (None, None),
    };
    // A reduced-LP basis resumes on the reduced LP only; a working basis needs the live LP.
    let live_lp = ctx.live_lp.filter(|_| cold_warm.is_none());
    let warm_status = match live_lp {
        Some(lp) => {
            let done = completion::complete_on_working_lp(
                lp,
                km,
                &fixed,
                policy::DetBudget::from_sub_ticks(
                    attempt
                        .budget_remaining_sub_ticks()
                        .unwrap_or(eff_work.sub_ticks()),
                ),
                working_warm,
                cancel_flag,
                attempt.clock_mut(),
            )?;
            resume_basis = done.resume_basis.map(CompletionBasis::Working);
            match done.status {
                completion::CompletionStatus::Undecided
                    if resume_basis.is_none()
                        && !attempt.is_expired()
                        && !clock::CancelToken::any_cancelled(ctx.cancel) =>
                {
                    None
                }
                status => Some(status),
            }
        }
        None => None,
    };
    let status = match warm_status {
        Some(status) => status,
        None => {
            let (_, default_pivots) = completion_budgets(km, ctx.lp_policy, None);
            let rem_work = attempt
                .budget_remaining_sub_ticks()
                .map_or(eff_work, clock::QuantizedCap::from_sub_ticks);
            let req = completion::CompletionRequest::new(km, &fixed, ctx.lp_policy)
                .with_objective(skeleton.active_slot);
            let done = completion::solve_exact_completion_resumable(
                &req,
                completion::CompletionBudget {
                    work_cap: rem_work,
                    pivot_cap: default_pivots,
                },
                cold_warm,
                cancel_flag,
                attempt.clock_mut(),
            );
            resume_basis = done.resume_basis.map(CompletionBasis::Cold);
            done.status
        }
    };
    let expired = resume_basis.is_some() || attempt.is_expired();
    let _ = attempt.finish();

    let candidate = match status {
        completion::CompletionStatus::OptimalExact { values } => verify_rational_candidate_at(
            km,
            None,
            values,
            CompletionTarget::new(skeleton.source, skeleton.rule, false, skeleton.active_slot),
            clock,
        )?,
        completion::CompletionStatus::Infeasible | completion::CompletionStatus::Undecided => None,
    };

    let end = if expired && candidate.is_none() {
        AttemptEnd::Expired
    } else {
        AttemptEnd::Settled
    };

    Ok(SkeletonCompletion {
        candidate,
        end,
        resume_basis,
    })
}

/// How a budgeted completion attempt ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttemptEnd {
    /// Answered (point, infeasible, or a failure more work would not fix).
    Settled,
    /// Stopped on its work budget.
    Expired,
}

/// A completion attempt stopped on its budget, resumable from the basis it reached.
#[derive(Clone, Debug)]
pub(crate) struct PendingCompletion {
    pub(crate) skeleton: PendingSkeleton,
    pub(crate) basis: CompletionBasis,
    /// Work already spent on this skeleton.
    pub(crate) invested_sub_ticks: u64,
}

/// Completion work account: an attempt is granted the largest of the caller's seed (one measured
/// LP solve), the remaining measured completion cost, and what the skeleton has already invested.
///
/// An expired attempt parks its basis, so a resumed skeleton keeps its investment; granting at
/// least that investment doubles the total per attempt, bounding the attempts on an unmeasured
/// completion by `log2(cost / seed)`. Callers add each attempt's priced fixed overhead (scans,
/// hold, basis load, restore) on top, so restarts never eat the grant.
#[derive(Clone, Debug, Default)]
pub(crate) struct CompletionAccount {
    expected_sub_ticks: u64,
    pending: Option<PendingCompletion>,
}

impl CompletionAccount {
    /// Work to grant an attempt on a skeleton that already invested `invested_sub_ticks`.
    pub(crate) fn grant_sub_ticks(&self, seed_sub_ticks: u64, invested_sub_ticks: u64) -> u64 {
        self.expected_sub_ticks
            .saturating_sub(invested_sub_ticks)
            .max(seed_sub_ticks)
            .max(invested_sub_ticks)
            .max(1)
    }

    /// Records an attempt on a skeleton that had invested `invested_sub_ticks` before spending
    /// `spent_sub_ticks`; a settled attempt's total is a measured completion cost.
    pub(crate) fn record(
        &mut self,
        invested_sub_ticks: u64,
        spent_sub_ticks: u64,
        end: AttemptEnd,
    ) {
        if end == AttemptEnd::Settled {
            let total = invested_sub_ticks.saturating_add(spent_sub_ticks);
            self.expected_sub_ticks = self.expected_sub_ticks.max(total);
        }
    }

    /// Parks an expired attempt so the next attempt resumes it.
    pub(crate) fn park(&mut self, pending: PendingCompletion) {
        self.pending = Some(pending);
    }

    /// Takes the parked attempt, if any.
    pub(crate) fn take_pending(&mut self) -> Option<PendingCompletion> {
        self.pending.take()
    }

    /// The parked attempt when it can resume here: a reduced-LP basis resumes anywhere, a
    /// working-LP basis only with a live LP.
    pub(crate) fn resumable(&self, has_live_lp: bool) -> Option<&PendingCompletion> {
        self.pending
            .as_ref()
            .filter(|p| has_live_lp || matches!(p.basis, CompletionBasis::Cold(_)))
    }

    /// Adopts `other`'s measurement and, when this account has none parked, its parked attempt.
    pub(crate) fn adopt(&mut self, other: Self) {
        self.expected_sub_ticks = self.expected_sub_ticks.max(other.expected_sub_ticks);
        if self.pending.is_none() {
            self.pending = other.pending;
        }
    }
}

/// Result of one [`complete_pending_skeleton`] attempt.
pub(crate) struct SkeletonCompletion {
    pub(crate) candidate: Option<heur::PrimalCandidate>,
    pub(crate) end: AttemptEnd,
    /// Basis an expired re-solve reached.
    pub(crate) resume_basis: Option<CompletionBasis>,
}

/// Basis a budget-stopped completion reached, by the LP it ran on.
#[derive(Clone, Debug)]
pub(crate) enum CompletionBasis {
    /// The caller's working LP with the integers fixed on its trail.
    Working(basis::BasisState),
    /// The skeleton's reduced continuous LP.
    Cold(completion::ColdCompletionBasis),
}

/// Fixes integer variables from `vals` and completes continuous variables via
/// metered exact LP completion (`solve_exact_completion_metered`), verifying all
/// constraints after passing an `O(nnz_int_rows)` pure-integer pre-check.
pub fn complete_and_verify_i64(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    source: heur::CandidateSource,
    rule: Option<heur::RuleFamily>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    complete_and_verify_target(
        km,
        vals,
        lp_policy,
        CompletionTarget::new(source, rule, false, 0),
        cancel,
        clock,
    )
}

pub(crate) fn complete_and_verify_target(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if vals.len() != km.num_cols() {
        return Ok(None);
    }

    if !pure_integer_rows_satisfied(km, vals, clock) {
        return Ok(None);
    }

    if !has_continuous_columns(km) {
        return verify_integer_values_at(
            km,
            vals,
            target.active_slot,
            target.source,
            target.rule,
            clock,
        );
    }

    let mut fixed = Vec::new();
    for (slot_idx, spec) in km.columns().iter().enumerate() {
        if spec.integrality == problem::column::Integrality::Integer
            && let Some(&val) = vals.get(slot_idx)
        {
            fixed.push((spec.id, val));
        }
    }

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(8).max(1)).unwrap_or(1),
    );

    let (work_cap, pivot_cap) =
        completion_budgets(km, lp_policy, target.work_cap_override_sub_ticks);
    let req = completion::CompletionRequest::new(km, &fixed, lp_policy)
        .with_objective(target.active_slot);
    let status = completion::solve_exact_completion_metered(
        &req,
        work_cap,
        pivot_cap,
        cancel.map(clock::CancelToken::as_atomic),
        clock,
    );

    match status {
        completion::CompletionStatus::OptimalExact { values } => verify_rational_candidate_at(
            km,
            None,
            values,
            CompletionTarget::new(target.source, target.rule, false, target.active_slot),
            clock,
        ),
        completion::CompletionStatus::Infeasible | completion::CompletionStatus::Undecided => {
            Ok(None)
        }
    }
}

/// Completes fixed integer column assignments `(col, val)` against `km` and verifies.
pub fn complete_fixed_integers(
    km: &model::Model,
    fixed: &[(problem::column::Id, i64)],
    lp_policy: &policy::LpBridgePolicy,
    source: heur::CandidateSource,
    rule: Option<heur::RuleFamily>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if fixed.len() == km.num_cols() && !has_continuous_columns(km) {
        let mut dense = vec![0_i64; km.num_cols()];
        for &(col, val) in fixed {
            if let Some(entry) = dense.get_mut(col.slot()) {
                *entry = val;
            }
        }

        return verify_integer_values(km, &dense, source, rule, clock);
    }

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(8).max(1)).unwrap_or(1),
    );

    let (work_cap, pivot_cap) = completion_budgets(km, lp_policy, None);
    let req = completion::CompletionRequest::new(km, fixed, lp_policy).with_objective(0);
    let status = completion::solve_exact_completion_metered(
        &req,
        work_cap,
        pivot_cap,
        cancel.map(clock::CancelToken::as_atomic),
        clock,
    );

    match status {
        completion::CompletionStatus::OptimalExact { values } => {
            verify_rational_candidate(km, None, values, source, rule, clock)
        }
        completion::CompletionStatus::Infeasible | completion::CompletionStatus::Undecided => {
            Ok(None)
        }
    }
}

/// Converts a canonical [`number::Rational`] to finite `f64` for heuristic steering,
/// scaling oversized numerators and denominators by bit-length so huge ratios do not
/// collapse into `inf / inf = NaN`.
#[must_use]
pub fn rational_to_f64(value: &number::Rational) -> Option<f64> {
    let f = value.to_f64_lossy();

    f.is_finite().then_some(f)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};
    use milp_exact::number;

    use crate::heur::row_eval;
    use crate::kernel::model;
    use crate::{heur, policy};

    fn knapsack_rows_model(n: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..n).filter_map(|_| b.add_binary().ok()).collect();
        for chunk in cols.chunks(4) {
            let terms: Vec<_> = chunk.iter().map(|c| (*c, 1_i64)).collect();
            let _ = b.add_linear(
                terms,
                problem::scalar::LinearRange::le(2_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            );
        }
        let obj: Vec<_> = cols.iter().map(|c| (*c, -1_i64)).collect();
        let _ = b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        );
        let prob = b.build().expect("problem");
        model::Model::from_problem(&prob).expect("model")
    }

    /// The initial propagation cap is priced from the model: it grows in proportion to the
    /// model across a size ladder (no absolute clamp) and always covers more than one root
    /// sweep, so a fixpoint that requeues rows still fits.
    #[test]
    fn initial_propagation_cap_scales_with_model_and_exceeds_one_sweep() {
        let clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut prev = 0_u64;
        for n in [64_usize, 1_024, 16_384] {
            let km = knapsack_rows_model(n);
            let cap = super::initial_propagation_cap_sub_ticks(&clk, &km);
            let nnz = u64::try_from(km.total_nnz()).unwrap_or(u64::MAX);
            let rows_cols = u64::try_from(km.columns().len().saturating_mul(2)).unwrap_or(0);
            let sweep = clk.weights().charge_for(
                clock::CounterFamily::Propagation,
                rows_cols.saturating_add(nnz.saturating_mul(2)),
            );
            assert!(cap > sweep.saturating_mul(2), "n={n}");
            if prev > 0 {
                // Sixteen times the model: the cap grows by the same factor.
                assert!(cap >= prev.saturating_mul(15), "n={n}");
                assert!(cap <= prev.saturating_mul(17), "n={n}");
            }
            prev = cap;
        }
    }

    #[test]
    fn verify_checks_indicator_and_cardinality_on_mixed_milp() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");

        b.add_indicator(
            x,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            [(z, 1_i64)],
            problem::scalar::LinearRange::between(5_i64, 10_i64).expect("ind range"),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("indicator");
        b.add_cardinality(
            [x, y],
            problem::constraint::CardinalitySense::AtMost,
            1,
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("cardinality");

        let prob = b.build().expect("problem");
        let km = model::Model::from_problem(&prob).expect("kernel model");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let lp_pol = policy::LpBridgePolicy::default();

        let bad_card = vec![
            number::Rational::from(1_i64),
            number::Rational::from(1_i64),
            number::Rational::from(6_i64),
        ];
        assert!(
            super::verify_rational_candidate(
                &km,
                Some(&prob),
                bad_card,
                heur::CandidateSource::Rounding,
                Some(heur::RuleFamily::Rounding),
                &mut clk,
            )
            .expect("verify ok")
            .is_none()
        );

        let bad_ind = vec![
            number::Rational::from(1_i64),
            number::Rational::from(0_i64),
            number::Rational::from(2_i64),
        ];
        assert!(
            super::verify_rational_candidate(
                &km,
                Some(&prob),
                bad_ind,
                heur::CandidateSource::Rounding,
                Some(heur::RuleFamily::Rounding),
                &mut clk,
            )
            .expect("verify ok")
            .is_none()
        );

        let good = super::complete_and_verify_i64(
            &km,
            &[0, 1, 0],
            &lp_pol,
            heur::CandidateSource::Rounding,
            Some(heur::RuleFamily::Rounding),
            None,
            &mut clk,
        )
        .expect("complete ok");
        assert!(good.is_some());

        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100));
        let mut inc =
            row_eval::IncrementalRows::from_model(&km, &[1, 1, 2], &mut frame).expect("rows");
        assert_eq!(inc.total_violated(), 2);
        inc.update_column(&km, 1, 1, 0, &[1, 0, 2], &mut frame);
        assert_eq!(inc.total_violated(), 1);
        inc.update_column(&km, 2, 2, 5, &[1, 0, 5], &mut frame);
        assert_eq!(inc.total_violated(), 0);
        let _ = frame.finish();
    }

    #[test]
    fn complete_and_verify_skips_lp_on_pure_integer_infeasible_and_meters_feasible_epigraph() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 100_i64).expect("z");
        // Pure-integer row: x0 + x1 >= 1.
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        // Epigraph mixed row: 2*x0 + 3*x1 - z <= 0.
        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let lp_pol = policy::LpBridgePolicy::default();

        // Pure-integer-infeasible point [0, 0, 0]: skips LP completion completely.
        let mut clk_infeas =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let res_infeas = super::complete_and_verify_i64(
            &km,
            &[0, 0, 0],
            &lp_pol,
            heur::CandidateSource::Rounding,
            Some(heur::RuleFamily::Rounding),
            None,
            &mut clk_infeas,
        )
        .expect("ok");
        assert!(res_infeas.is_none());
        assert_eq!(clk_infeas.family_count(clock::CounterFamily::Engine), 0);
        assert_eq!(
            clk_infeas.family_count(clock::CounterFamily::Factorisation),
            0
        );
        assert!(clk_infeas.family_count(clock::CounterFamily::Scan) > 0);

        // Pure-integer-feasible point [1, 0, 0] proceeds past epigraph row to metered LP completion.
        let mut clk_feas =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let cand = super::complete_and_verify_i64(
            &km,
            &[1, 0, 0],
            &lp_pol,
            heur::CandidateSource::Rounding,
            Some(heur::RuleFamily::Rounding),
            None,
            &mut clk_feas,
        )
        .expect("ok")
        .expect("feasible epigraph completion");
        assert_eq!(cand.objective, number::Rational::from(2_i64));
        assert!(clk_feas.spent_sub_ticks() > 0);
        assert!(
            clk_feas.family_count(clock::CounterFamily::Engine) > 0
                || clk_feas.family_count(clock::CounterFamily::Factorisation) > 0
        );

        let (work_cap, pivot_cap) = super::completion_budgets(&km, &lp_pol, None);
        assert!(work_cap.sub_ticks() >= clock::DetClock::work_units_to_sub_ticks(16_384));
        assert!(pivot_cap >= 512);

        let fixed_cand = super::complete_fixed_integers(
            &km,
            &[(x0, 1), (x1, 0)],
            &lp_pol,
            heur::CandidateSource::Rounding,
            Some(heur::RuleFamily::Rounding),
            None,
            &mut clk_feas,
        )
        .expect("ok")
        .expect("fixed completion");
        assert_eq!(fixed_cand.objective, number::Rational::from(2_i64));
    }

    #[test]
    fn active_slot_threads_into_coeffs_ranking_and_skeleton_completion() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 10_i64), (x1, 2_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl1");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        assert_eq!(super::objective_coeffs_i64_at(&km, 1), vec![10, 2, 1]);
        assert_eq!(super::objective_coeffs_f64_at(&km, 1), vec![10.0, 2.0, 1.0]);

        let mut skels = vec![
            super::PendingSkeleton {
                values: vec![1, 0, 0],
                source: heur::CandidateSource::Rounding,
                rule: Some(heur::RuleFamily::Rounding),
                active_slot: 1,
            },
            super::PendingSkeleton {
                values: vec![0, 1, 0],
                source: heur::CandidateSource::Rounding,
                rule: Some(heur::RuleFamily::Rounding),
                active_slot: 1,
            },
        ];
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        super::rank_skeletons_by_int_obj(&km, 1, &mut skels, &mut clk);
        assert_eq!(
            skels.first().map(|s| s.values.as_slice()),
            Some(&[0, 1, 0][..])
        );
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let top = skels.first().expect("top");
        let cand = super::complete_pending_skeleton(
            &km,
            top,
            crate::heur::verify::SkeletonCompletionCtx {
                lp_policy: &policy::LpBridgePolicy::default(),
                live_lp: None,
                warm: None,
                work_cap: clock::QuantizedCap::from_ticks(50_000),
                cancel: None,
            },
            frame.clock_mut(),
        )
        .expect("ok")
        .candidate
        .expect("completed on slot 1");
        let _ = frame.finish();
        // At [0, 1, 3], level-1 objective is 10*0 + 2*1 + 1*3 = 5.
        assert_eq!(cand.objective, number::Rational::from(5_i64));
    }

    #[test]
    fn rational_to_f64_scales_oversized_big_rationals_without_nan() {
        let two_pow_1500 = num_bigint::BigInt::from(1_u64) << 1500_usize;
        let big_ratio = num_rational::BigRational::new(two_pow_1500.clone() * 3_i64, two_pow_1500);
        let r = number::Rational::from_big(big_ratio);
        assert_eq!(super::rational_to_f64(&r), Some(3.0));

        let overflow =
            num_rational::BigRational::from_integer(num_bigint::BigInt::from(1_u64) << 1500_usize);
        assert_eq!(
            super::rational_to_f64(&number::Rational::from_big(overflow)),
            None
        );
    }

    #[test]
    fn completion_account_grants_the_seed_until_a_settled_attempt_measures_more() {
        for seed in [1_u64, 1_000, 1_000_000] {
            let mut acct = super::CompletionAccount::default();
            assert_eq!(acct.grant_sub_ticks(seed, 0), seed);
            acct.record(0, seed, super::AttemptEnd::Expired);
            assert_eq!(acct.grant_sub_ticks(seed, 0), seed);
            acct.record(seed, seed.saturating_mul(4), super::AttemptEnd::Settled);
            assert_eq!(acct.grant_sub_ticks(seed, 0), seed.saturating_mul(5));
            assert_eq!(
                acct.grant_sub_ticks(seed, seed.saturating_mul(2)),
                seed.saturating_mul(3)
            );
            assert_eq!(
                acct.grant_sub_ticks(seed, seed.saturating_mul(9)),
                seed.saturating_mul(9)
            );
            acct.record(0, seed / 2, super::AttemptEnd::Settled);
            assert_eq!(acct.grant_sub_ticks(seed, 0), seed.saturating_mul(5));
        }
    }

    #[test]
    fn completion_account_resumes_and_accumulates_investment() {
        for (total, seed) in [(10_u64, 3_u64), (9, 3), (1_000, 1), (7, 10)] {
            let mut acct = super::CompletionAccount::default();
            let mut invested = 0_u64;
            let mut attempts = 0_u64;
            loop {
                attempts = attempts.saturating_add(1);
                let grant = acct.grant_sub_ticks(seed, invested);
                let spent = grant.min(total.saturating_sub(invested));
                let end = if invested.saturating_add(spent) >= total {
                    super::AttemptEnd::Settled
                } else {
                    super::AttemptEnd::Expired
                };
                acct.record(invested, spent, end);
                invested = invested.saturating_add(spent);
                if end == super::AttemptEnd::Settled {
                    break;
                }
            }
            assert_eq!(invested, total);
            let doublings = u64::from(total.div_ceil(seed).next_power_of_two().trailing_zeros());
            assert!(
                attempts <= doublings.saturating_add(2),
                "{attempts} attempts"
            );
            assert_eq!(acct.grant_sub_ticks(seed, 0), total.max(seed));
        }
    }

    #[test]
    fn evaluate_level_objective_exact_matches_naive_across_mixed_rational_scales() {
        let primes = [
            3_i128, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79,
            83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137,
        ];
        for n in [8_usize, 32, 128] {
            let mut b = problem::builder::Builder::new();
            let mut cols = Vec::with_capacity(n);
            let mut terms = Vec::with_capacity(n);
            let mut vals = Vec::with_capacity(n);
            for i in 0..n {
                let col = b
                    .add_continuous(-1_000_000_000_i64, 1_000_000_000_i64)
                    .expect("col");
                cols.push(col);
                let coeff = match i % 5 {
                    0 => 0_i64,
                    1 => -1_000_000_007_i64,
                    2 => 99_999_989_i64,
                    3 => i64::try_from((i % 29) + 2).expect("coeff"),
                    _ => -7_i64,
                };
                if coeff != 0 {
                    terms.push((col, coeff));
                }
                let val = match i % 6 {
                    0 => number::Rational::zero(),
                    1 => number::Rational::from(i64::try_from(i * 1_000_003).expect("int")),
                    2 => number::Rational::new(1_000_000_000_000_000_i128, 1).expect("big_int"),
                    3 => {
                        let p = primes.get(i % primes.len()).copied().unwrap_or(3);
                        let p2 = primes.get((i + 7) % primes.len()).copied().unwrap_or(5);
                        number::Rational::new(i128::from(coeff.max(1)) * 17 + 1, p * p2)
                            .expect("prime_rat")
                    }
                    4 => number::Rational::new(1_i128 << 50, 11 * 13).expect("wide_rat"),
                    _ => number::Rational::new(7, 19).expect("small_rat"),
                };
                vals.push(val);
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                terms,
                -12_345_678_901_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");

            let spec = km.levels().first().expect("lvl");
            let mut expected = super::BigRational::from_integer(super::BigInt::from(spec.offset));
            for term in km.level_terms(0) {
                if let Some(val) = vals.get(term.column.slot()) {
                    expected += val.to_big_rational() * super::BigInt::from(term.coeff);
                }
            }
            let got = super::evaluate_level_objective_exact(&km, 0, &vals);
            assert_eq!(got, number::Rational::from_big(expected), "n={n}");
        }
    }
}
