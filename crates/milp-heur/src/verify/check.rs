//! Exact rational and integer candidate verification plus metered row violation counting.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;

use milp_core::{check, clock, domain, problem};
use milp_exact::number;
use milp_model::kernel::model;
use milp_model::lp_bridge::verify as lp_verify;

use super::completion_stage::CompletionTarget;
use super::objective::{
    evaluate_level_objective_exact, has_continuous_columns, in_endpoint_box_i64,
};
use crate as heur;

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

    for (spec, &val) in cols.iter().zip(vals.iter()) {
        if clock.is_frame_expired() {
            flush_scan_ops(&mut scan_ops, clock);
            return None;
        }
        scan_ops = scan_ops.saturating_add(1);
        if in_scope(spec) && !in_endpoint_box_i64(spec.lower, spec.upper, val) {
            violations = violations.saturating_add(1);
            if stop_on_first {
                flush_scan_ops(&mut scan_ops, clock);
                return Some(violations);
            }
        }
        if scan_ops >= 64 {
            flush_scan_ops(&mut scan_ops, clock);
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
            if v != 0 && v != 1 {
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
        if lit_v != 0 && lit_v != 1 {
            violations = violations.saturating_add(1);
            if stop_on_first {
                flush_scan_ops(&mut scan_ops, clock);
                return Some(violations);
            }
            continue;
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

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_model::kernel::model;

    #[test]
    fn count_pure_int_violations_checks_bounds_and_binary_domains() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().unwrap();
        let x1 = b.add_binary().unwrap();
        let z = b.add_binary().unwrap();
        let y = b.add_integer(0, 5).unwrap();
        b.add_cardinality(
            [x0, x1],
            problem::constraint::CardinalitySense::AtMost,
            1,
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
        b.add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(y, 1)],
            domain::Range::AtLeast(3),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .unwrap();
        let km = model::Model::from_problem(&b.build().unwrap()).unwrap();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        // Valid assignment: x0=1, x1=0, z=0, y=0.
        assert_eq!(
            super::count_pure_int_violations_metered(&km, &[1, 0, 0, 0], &mut clk),
            Some(0)
        );
        // Out-of-bounds integer y=6 must count as a violation even when all rows pass.
        assert_eq!(
            super::count_pure_int_violations_metered(&km, &[1, 0, 0, 6], &mut clk),
            Some(1)
        );
        // Non-binary cardinality members [2, -1] sum to 1 <= 1, but must fail domain check.
        assert!(
            super::count_pure_int_violations_metered(&km, &[2, -1, 0, 0], &mut clk).unwrap() >= 1
        );
        // Non-binary indicator literal z=2 must fail binary domain check.
        assert!(
            super::count_pure_int_violations_metered(&km, &[0, 0, 2, 0], &mut clk).unwrap() >= 1
        );
    }
}
