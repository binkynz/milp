//! Exact rational and integer candidate verification plus metered row violation counting.

use std::ops::ControlFlow;

use milp_core::{check, clock, domain, problem};
use milp_exact::number;
use milp_model::kernel::model;
use milp_model::lp_bridge::verify as lp_verify;

use super::completion_stage;
use super::objective;
use crate as heur;
use crate::adapter_budget;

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
        completion_stage::CompletionTarget::new(source, rule, false, 0),
        clock,
    )
}

pub(crate) fn verify_rational_candidate_at(
    km: &model::Model,
    problem_ref: Option<&problem::Problem>,
    values: Vec<number::Rational>,
    target: completion_stage::CompletionTarget,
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
            && br < num_rational::BigRational::from_integer(num_bigint::BigInt::from(lo))
        {
            return Ok(None);
        }
        if let Some(hi) = spec.upper.finite()
            && br > num_rational::BigRational::from_integer(num_bigint::BigInt::from(hi))
        {
            return Ok(None);
        }
    }

    match lp_verify::verify_exact_rational_candidate(km, &values, clock) {
        Ok(()) => {}
        Err(lp_verify::VerifyError::RationalCandidateInvalid) => return Ok(None),
        Err(other) => return Err(heur::HeurError::from(other)),
    }

    let checked = lp_verify::check_indicators_and_cardinalities_exact(km, &values);
    if checked.visited_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(checked.visited_ops.div_ceil(8).max(1)).unwrap_or(1),
        );
    }
    if !checked.valid {
        return Ok(None);
    }

    if let Some(prob) = problem_ref
        && check::check_problem(prob, &values, check::CheckMode::Integral).is_err()
    {
        return Ok(None);
    }

    let objective = objective::evaluate_level_objective_exact(km, target.active_slot, &values);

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
    if vals.len() != km.num_cols() || objective::has_continuous_columns(km) {
        return Ok(None);
    }

    let rationals: Vec<number::Rational> =
        vals.iter().copied().map(number::Rational::from).collect();

    verify_rational_candidate_at(
        km,
        None,
        rationals,
        completion_stage::CompletionTarget::new(source, rule, false, active_slot),
        clock,
    )
}

/// Exactly verifies the full `i64` point `vals` (continuous columns included). A metered
/// integer screen that stops at the first violation runs first, so rejecting a point costs
/// at most one scan rather than a rational certification.
pub(crate) fn verify_full_i64_point_at(
    km: &model::Model,
    vals: &[i64],
    target: completion_stage::CompletionTarget,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if vals.len() != km.num_cols()
        || count_violations_inner(km, vals, RowScope::FullPoint, true, OnExpiry::Abort, clock)
            != Some(0)
    {
        return Ok(None);
    }
    clock.record_scan(vals.len().div_ceil(8).max(1));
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
    count_violations_inner(
        km,
        vals,
        RowScope::IntegerOnly,
        true,
        OnExpiry::Abort,
        clock,
    ) == Some(0)
}

/// [`pure_integer_rows_satisfied`] for a point a rule already holds: the scan also finishes on
/// an expired frame, so a point reached with the last of the budget is not lost.
pub(crate) fn found_point_satisfies_integer_rows(
    km: &model::Model,
    vals: &[i64],
    clock: &mut clock::DetClock,
) -> bool {
    count_violations_inner(
        km,
        vals,
        RowScope::IntegerOnly,
        true,
        OnExpiry::Finish,
        clock,
    ) == Some(0)
}

/// Counts exact integer-only constraint violations on `vals`, returning `None`
/// if `clock.is_frame_expired()` triggers mid-scan.
#[must_use]
pub(crate) fn count_pure_int_violations_metered(
    km: &model::Model,
    vals: &[i64],
    clock: &mut clock::DetClock,
) -> Option<usize> {
    count_violations_inner(
        km,
        vals,
        RowScope::IntegerOnly,
        false,
        OnExpiry::Abort,
        clock,
    )
}

/// Constraints evaluated by [`count_violations_inner`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum RowScope {
    /// Integer column bounds and constraints over integer columns only.
    IntegerOnly,
    /// Every column bound and every constraint, continuous columns at their `i64` values.
    FullPoint,
}

/// What [`count_violations_inner`] does once its frame expires.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OnExpiry {
    /// Gives up without an answer.
    Abort,
    /// Finishes the scan, still charging it.
    Finish,
}

fn count_violations_inner(
    km: &model::Model,
    vals: &[i64],
    scope: RowScope,
    stop_on_first: bool,
    on_expiry: OnExpiry,
    clock: &mut clock::DetClock,
) -> Option<usize> {
    if vals.len() != km.num_cols() {
        return None;
    }
    let point = PointCheck { km, vals, scope };
    let mut tally = ViolationTally {
        violations: 0,
        scan: adapter_budget::BatchedScan::new(8),
        stop_on_first,
        on_expiry,
        clock,
    };
    let scanned = point.tally_all(&mut tally);
    tally.scan.flush(tally.clock);

    match scanned {
        ControlFlow::Continue(()) | ControlFlow::Break(Stop::FirstViolation) => {
            Some(tally.violations)
        }
        ControlFlow::Break(Stop::Expired) => None,
    }
}

/// Why a scan ended before its last constraint.
enum Stop {
    Expired,
    FirstViolation,
}

/// Counts violated constraints and charges the scan in batches.
struct ViolationTally<'a> {
    violations: usize,
    scan: adapter_budget::BatchedScan,
    stop_on_first: bool,
    on_expiry: OnExpiry,
    clock: &'a mut clock::DetClock,
}

impl ViolationTally<'_> {
    /// Charges `ops` and counts a violation unless `holds`.
    fn check(&mut self, ops: usize, holds: impl FnOnce() -> bool) -> ControlFlow<Stop> {
        if self.on_expiry == OnExpiry::Abort && self.clock.is_frame_expired() {
            return ControlFlow::Break(Stop::Expired);
        }
        self.scan.add(ops, self.clock);
        if holds() {
            return ControlFlow::Continue(());
        }
        self.violations = self.violations.saturating_add(1);
        if self.stop_on_first {
            return ControlFlow::Break(Stop::FirstViolation);
        }

        ControlFlow::Continue(())
    }
}

/// An `i64` point under the constraints in `scope`; the others count as holding.
struct PointCheck<'a> {
    km: &'a model::Model,
    vals: &'a [i64],
    scope: RowScope,
}

impl PointCheck<'_> {
    fn tally_all(&self, tally: &mut ViolationTally<'_>) -> ControlFlow<Stop> {
        for (spec, &val) in self.km.columns().iter().zip(self.vals) {
            tally.check(1, || {
                !self.covers_column(spec)
                    || objective::in_endpoint_box_i64(spec.lower, spec.upper, val)
            })?;
        }
        for (slot, row) in self.km.linear_rows().iter().enumerate() {
            let terms = self.km.linear_terms(slot);
            tally.check(terms.len().max(1), || {
                !self.covers_terms(terms) || self.activity_in(terms, row.range)
            })?;
        }
        for (slot, card) in self.km.cardinalities().iter().enumerate() {
            let members = self.km.cardinality_columns(slot);
            tally.check(members.len().max(1), || {
                self.cardinality_holds(card, members)
            })?;
        }
        for (slot, ind) in self.km.indicators().iter().enumerate() {
            let terms = self.km.indicator_terms(slot);
            tally.check(terms.len().max(1), || self.indicator_holds(ind, terms))?;
        }

        ControlFlow::Continue(())
    }

    fn value(&self, col: problem::column::Id) -> i64 {
        self.vals.get(col.slot()).copied().unwrap_or(0)
    }

    fn covers_column(&self, spec: &model::ColumnSpec) -> bool {
        self.scope == RowScope::FullPoint
            || spec.integrality == problem::column::Integrality::Integer
    }

    fn covers(&self, col: problem::column::Id) -> bool {
        self.km
            .columns()
            .get(col.slot())
            .is_some_and(|spec| self.covers_column(spec))
    }

    fn covers_terms(&self, terms: &[model::CsrTerm]) -> bool {
        terms.iter().all(|t| t.coeff == 0 || self.covers(t.column))
    }

    /// Whether the exact activity of `terms` lies in `range`.
    fn activity_in(&self, terms: &[model::CsrTerm], range: domain::Range) -> bool {
        let act = terms.iter().try_fold(0_i128, |act, term| {
            i128::from(term.coeff)
                .checked_mul(i128::from(self.value(term.column)))
                .and_then(|p| act.checked_add(p))
        });
        if let Some(act) = act {
            return range.contains(act);
        }
        let act: num_bigint::BigInt = terms
            .iter()
            .map(|term| {
                num_bigint::BigInt::from(term.coeff)
                    * num_bigint::BigInt::from(self.value(term.column))
            })
            .sum();
        let (lo, hi) = range.bounds();

        lo.is_none_or(|l| act >= num_bigint::BigInt::from(l))
            && hi.is_none_or(|h| act <= num_bigint::BigInt::from(h))
    }

    fn cardinality_holds(
        &self,
        card: &model::CardinalitySpec,
        members: &[problem::column::Id],
    ) -> bool {
        let mut ones = 0_i128;
        for &col in members {
            let val = self.value(col);
            if val != 0 && val != 1 {
                return false;
            }
            ones = ones.saturating_add(i128::from(val));
        }
        let rhs = i128::from(card.rhs);

        match card.sense {
            problem::constraint::CardinalitySense::AtMost => ones <= rhs,
            problem::constraint::CardinalitySense::AtLeast => ones >= rhs,
            problem::constraint::CardinalitySense::Equal => ones == rhs,
        }
    }

    fn indicator_holds(&self, ind: &model::IndicatorSpec, terms: &[model::CsrTerm]) -> bool {
        if !self.covers(ind.literal) || !self.covers_terms(terms) {
            return true;
        }
        let literal = self.value(ind.literal);
        if literal != 0 && literal != 1 {
            return false;
        }
        let is_active = ind.active_on.matches_i64(literal);
        let payload_holds = self.activity_in(terms, ind.range);

        match ind.mode {
            problem::constraint::IndicatorMode::If => !is_active || payload_holds,
            problem::constraint::IndicatorMode::OnlyIf => !payload_holds || is_active,
            problem::constraint::IndicatorMode::Iff => is_active == payload_holds,
            _ => false,
        }
    }
}

// The standard 64-bit FNV-1a parameters.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Deterministic FNV-style hash over all integer column coordinates of `km`.
#[must_use]
pub(crate) fn hash_int_columns(km: &model::Model, vals: &[i64]) -> u64 {
    hash_int_values(
        vals,
        km.columns()
            .iter()
            .map(|spec| spec.integrality == problem::column::Integrality::Integer),
    )
}

/// Deterministic FNV-style hash over the coordinates of `vals` that `included` marks.
#[must_use]
pub(crate) fn hash_int_values(vals: &[i64], included: impl IntoIterator<Item = bool>) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    for (idx, (&v, included)) in vals.iter().zip(included).enumerate() {
        if included {
            h ^= (v as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h = h.rotate_left(13) ^ u64::try_from(idx).unwrap_or(0);
            h = h.wrapping_mul(FNV_PRIME);
        }
    }

    h
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, util};
    use milp_model::kernel::model;

    #[test]
    fn integer_hashes_use_the_standard_fnv_parameters() {
        assert_eq!(super::FNV_OFFSET_BASIS, util::fnv1a_64(&[]));
        assert_eq!(super::FNV_PRIME, util::fnv1a_64_update(1, &[0]));
    }

    #[test]
    fn integer_hashes_read_marked_coordinates_and_their_slots_only() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 9).unwrap();
        let _ = b.add_continuous(0, 9).unwrap();
        let _ = b.add_integer(0, 9).unwrap();
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let km = model::Model::from_problem(&b.build().unwrap()).unwrap();

        let hash = super::hash_int_columns(&km, &[3, 5, 4]);
        assert_eq!(
            hash,
            super::hash_int_values(&[3, 5, 4], [true, false, true])
        );
        assert_eq!(hash, super::hash_int_columns(&km, &[3, 8, 4]));
        assert_ne!(hash, super::hash_int_columns(&km, &[4, 5, 3]));
        assert_ne!(
            hash,
            super::hash_int_values(&[3, 4, 5], [true, true, false])
        );
        assert_eq!(
            super::hash_int_values(&[3], [false]),
            super::FNV_OFFSET_BASIS
        );
    }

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
