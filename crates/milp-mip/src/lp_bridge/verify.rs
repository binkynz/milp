//! Exact dual, Farkas, primal-dual, and rational candidate verification helpers enforcing
//! `SteeringOnly` vs. `safe_direct()` contracts.
//!
//! Verification that decides acceptance (rational candidates, reduced-cost extraction) is charged
//! to the caller's clock. The debug-build Farkas re-verification stays on a muted lane, because a
//! check that only runs with `debug_assertions` must not make debug and release builds charge
//! different work; primal-dual certificate re-verification is muted inside the simplex crate.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;
use thiserror::Error;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::column;
use milp_exact::{number, value};
use milp_lp::verify as lp_verify;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{bound, cert, model as simplex_model, session as simplex_session, solve};

use crate::kernel::model;
use crate::policy;

/// Errors raised when an exact verification check detects corruption or failure.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum VerifyError {
    /// Simplex certificate confirmation failed against current session trail/version.
    #[error("simplex certificate binding confirmation failed: {error}")]
    ConfirmationFailed {
        /// Underlying confirmation mismatch.
        #[from]
        error: cert::ConfirmationError,
    },
    /// Simplex invariant check returned an internal verification failure.
    #[error("simplex invariant verification failed during safe bound reconstruction")]
    SimplexInvariant,
    /// Verified Farkas certificate did not confirm dual infeasibility.
    #[error("Farkas certificate failed exact verification check")]
    FarkasRejected,
    /// Verified primal-dual certificate failed exact verification check.
    #[error("primal-dual certificate failed exact verification check")]
    PrimalDualRejected,
    /// Rational candidate violated model bounds or a linear constraint.
    #[error("rational primal candidate failed exact linear constraint check")]
    RationalCandidateInvalid,
}

/// Extracted bound and optional exact primal-dual certification summary.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedBounds {
    /// Exact safe dual bound reconstructed per [`policy::BoundEvalMode`].
    pub safe_bound: Option<bound::Safe>,
    /// Extracted owned primal-dual certificate awaiting session confirmation, if requested.
    pub primal_dual: Option<cert::PrimalDual>,
}

/// Reduced-cost magnitude noise floor shared by reduced-cost extraction and fixing.
pub(crate) const REDUCED_COST_ZERO_TOL: f64 = 1e-5;
const GAP_SAFETY_UPPER_FRACTION: f64 = 1.0 + 1e-6;
const GAP_SAFETY_ABS_EPS: f64 = 1e-9;
const RC_SAFETY_LOWER_FRACTION: f64 = 1.0 - 1e-6;

/// Exact positive reduced-cost magnitude stored inline as a 384-bit [`value::Value`]
/// without heap allocation whenever representable.
#[derive(Clone, Debug, Eq)]
pub enum ReducedCostMagnitude {
    /// Inline 384-bit exact positive rational magnitude (`> 0`).
    Value(value::Value),
    /// Heap-backed fallback when negating `Wide::MIN` overflows 384 bits.
    Big(Box<number::Rational>),
}

impl PartialEq for ReducedCostMagnitude {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Value(lhs), Self::Value(rhs)) => lhs == rhs,
            (Self::Big(lhs), Self::Big(rhs)) => lhs == rhs,
            _ => self.to_rational() == other.to_rational(),
        }
    }
}

impl ReducedCostMagnitude {
    /// Wraps an already-positive 384-bit [`value::Value`] without allocating.
    #[must_use]
    pub fn from_positive_value(val: value::Value) -> Self {
        Self::Value(val)
    }

    /// Wraps a negative 384-bit [`value::Value`] by exact negation, falling back to
    /// [`Self::Big`] only if negating `Wide::MIN` overflows 384 bits.
    #[must_use]
    pub fn from_negative_value(val: value::Value) -> Self {
        match val.negated() {
            Some(neg) => Self::Value(neg),
            None => Self::Big(Box::new(number::Rational::from_big(
                -number::Rational::from_value(val).into_big_rational(),
            ))),
        }
    }

    /// Wraps an exact positive [`number::Rational`].
    #[must_use]
    pub fn from_rational(val: number::Rational) -> Self {
        Self::Big(Box::new(val))
    }

    /// Returns a floating-point approximation for steering/filtering checks.
    #[must_use]
    pub fn approximate(&self) -> f64 {
        match self {
            Self::Value(v) => v.approximate(),
            Self::Big(r) => r.to_f64_lossy(),
        }
    }

    /// Converts this magnitude into a canonical [`number::Rational`].
    #[must_use]
    pub fn to_rational(&self) -> number::Rational {
        match self {
            Self::Value(v) => number::Rational::from_value(*v),
            Self::Big(r) => (**r).clone(),
        }
    }

    /// Converts this magnitude into an owned [`BigRational`].
    #[must_use]
    pub fn to_big_rational(&self) -> BigRational {
        match self {
            Self::Value(v) => number::Rational::from_value(*v).into_big_rational(),
            Self::Big(r) => r.to_big_rational(),
        }
    }
}

/// Conservatively widens `incumbent_cutoff - lp_lower_bound` into an `f64` gap upper bound.
///
/// Returns `None` when the relaxation lower bound strictly exceeds `incumbent_cutoff`.
#[must_use]
pub(crate) fn compute_safe_gap_f64(
    lp_lower_bound: &number::Rational,
    incumbent_cutoff: &number::Rational,
) -> Option<f64> {
    if incumbent_cutoff < lp_lower_bound {
        return None;
    }
    let gap_rat = incumbent_cutoff.clone() - lp_lower_bound.clone();
    let gap_f64 = gap_rat.to_f64_lossy();
    if !gap_f64.is_finite() || gap_f64 < 0.0 {
        return None;
    }
    // Widen the gap conservatively so finite `f64` rounding never under-estimates `floor(gap / |rc|)`.
    Some(gap_f64 * GAP_SAFETY_UPPER_FRACTION + GAP_SAFETY_ABS_EPS)
}

/// Computes a conservative upper bound `floor(gap / safe_rc)` on allowed integer distance from an anchor.
#[must_use]
pub(crate) fn compute_safe_integer_delta(gap: f64, magnitude_rc: f64) -> i64 {
    if !gap.is_finite() || !magnitude_rc.is_finite() || magnitude_rc <= REDUCED_COST_ZERO_TOL {
        return i64::MAX / 2;
    }
    let safe_rc = magnitude_rc * RC_SAFETY_LOWER_FRACTION;
    if !safe_rc.is_finite() || safe_rc <= 0.0 {
        return i64::MAX / 2;
    }
    let ratio = gap / safe_rc;
    if !ratio.is_finite() || ratio >= 1e15 {
        return i64::MAX / 2;
    }
    let clamped = ratio.floor().max(0.0);

    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped >= 0.0 and ratio < 1e15 fits well inside signed i64"
    )]
    {
        clamped as i64
    }
}

/// Scope controlling reduced-cost extraction upon an optimal simplex solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReducedCostCapture<'a> {
    /// Skip reduced-cost extraction entirely.
    Off,
    /// Extract all nonzero nonbasic integer reduced costs (e.g. root LP optimal-face table).
    All,
    /// Extract only entries capable of tightening active session bounds against a raw incumbent cutoff.
    FixingCutoff(&'a number::Rational),
}

/// Exact anchored reduced cost extracted from an optimal simplex solve.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawReducedCost {
    /// Canonical MIP column slot.
    pub column: column::Id,
    /// Nonbasic anchored domain side (`Lower` when `rc > 0`, `Upper` when `rc < 0`).
    pub anchor_side: domain::Side,
    /// Active simplex session lower bound at optimum.
    pub session_lower: i64,
    /// Active simplex session upper bound at optimum.
    pub session_upper: i64,
    /// Exact positive reduced-cost magnitude `|rc|`.
    pub abs_rc: ReducedCostMagnitude,
}

/// Exact safe LP lower bound paired with nonzero nonbasic reduced costs from one dual proof.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawReducedCostBundle {
    /// Exact safe dual lower bound produced by the same dual proof object as `entries`.
    pub lp_bound: value::Value,
    /// Nonzero anchored nonbasic reduced costs.
    pub entries: Vec<RawReducedCost>,
}

/// Extracts exact safe lower bounds paired with nonbasic reduced costs for integer columns,
/// charging one [`clock::CounterFamily::Scan`] unit per mapped column scanned to `clock` once a
/// direct safe bound exists (reduced-cost fixing steers the search), returning `Ok(None)` under
/// [`policy::BoundEvalMode::SteeringOnly`] or whenever exact reduced-cost certification cannot
/// certify without free-column correction.
pub fn extract_safe_reduced_costs(
    view: &solve::solution::View<'_>,
    col_map: &[simplex_model::column::Id],
    col_integrality: &[column::Integrality],
    eval_mode: policy::BoundEvalMode,
    clock: &mut clock::DetClock,
) -> Result<Option<RawReducedCostBundle>, VerifyError> {
    extract_safe_reduced_costs_filtered(view, col_map, col_integrality, eval_mode, None, clock)
}

/// Variant of [`extract_safe_reduced_costs`] that, when `raw_cutoff` is provided (`strict_rc_cutoff - offset`),
/// skips already-dominated relaxations without charging `Scan` and filters out fixed columns,
/// below-tolerance reduced costs, and columns whose conservative integer delta cannot tighten
/// active simplex bounds before any heap/rational conversion.
pub(crate) fn extract_safe_reduced_costs_filtered(
    view: &solve::solution::View<'_>,
    col_map: &[simplex_model::column::Id],
    col_integrality: &[column::Integrality],
    eval_mode: policy::BoundEvalMode,
    raw_cutoff: Option<&number::Rational>,
    clock: &mut clock::DetClock,
) -> Result<Option<RawReducedCostBundle>, VerifyError> {
    if eval_mode == policy::BoundEvalMode::SteeringOnly {
        return Ok(None);
    }

    (|| -> Result<Option<RawReducedCostBundle>, VerifyError> {
        let Some(lp_bound) = view
            .safe_direct()
            .map_err(|_| VerifyError::SimplexInvariant)?
        else {
            return Ok(None);
        };
        let safe_gap = match raw_cutoff {
            Some(cutoff) => {
                let lp_lb = number::Rational::from_value(lp_bound.value());
                let Some(gap) = compute_safe_gap_f64(&lp_lb, cutoff) else {
                    return Ok(None);
                };
                Some(gap)
            }
            None => None,
        };
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(col_map.len().max(1)).unwrap_or(u64::MAX),
        );
        let mut entries = Vec::new();
        for (slot, &sid) in col_map.iter().enumerate() {
            if col_integrality.get(slot).copied() != Some(column::Integrality::Integer) {
                continue;
            }
            let expected_side = match view.status(sid) {
                Some(simplex_snapshot::Status::Lower) => domain::Side::Lower,
                Some(simplex_snapshot::Status::Upper) => domain::Side::Upper,
                None | Some(simplex_snapshot::Status::Basic) => continue,
            };
            let Some(cb) = view.column_bounds(sid) else {
                continue;
            };
            let (lo, hi) = (cb.lower(), cb.upper());
            if safe_gap.is_some() && lo >= hi {
                continue;
            }
            let Some(rc) = view
                .safe_reduced_cost(sid)
                .map_err(|_| VerifyError::SimplexInvariant)?
            else {
                continue;
            };
            let rc_val = rc.value();
            let abs_rc = match (expected_side, rc_val.sign()) {
                (domain::Side::Lower, Ordering::Greater) => {
                    ReducedCostMagnitude::from_positive_value(rc_val)
                }
                (domain::Side::Upper, Ordering::Less) => {
                    ReducedCostMagnitude::from_negative_value(rc_val)
                }
                _ => continue,
            };
            if let Some(gap) = safe_gap {
                let mag_rc = abs_rc.approximate();
                if !mag_rc.is_finite() || mag_rc <= REDUCED_COST_ZERO_TOL {
                    continue;
                }
                let delta = compute_safe_integer_delta(gap, mag_rc);
                let can_tighten = match expected_side {
                    domain::Side::Lower => {
                        lo.checked_add(delta).is_some_and(|nh| nh < hi && nh >= lo)
                    }
                    domain::Side::Upper => {
                        hi.checked_sub(delta).is_some_and(|nl| nl > lo && nl <= hi)
                    }
                };
                if !can_tighten {
                    continue;
                }
            }
            let Ok(slot_u32) = u32::try_from(slot) else {
                continue;
            };
            entries.push(RawReducedCost {
                column: column::Id::new(slot_u32),
                anchor_side: expected_side,
                session_lower: lo,
                session_upper: hi,
                abs_rc,
            });
        }
        if entries.is_empty() {
            Ok(None)
        } else {
            Ok(Some(RawReducedCostBundle {
                lp_bound: lp_bound.value(),
                entries,
            }))
        }
    })()
}

/// Extracts exact safe lower bounds from `view` honoring [`policy::BoundEvalMode`]:
///
/// - [`policy::BoundEvalMode::SteeringOnly`] skips exact safe reconstruction completely.
/// - [`policy::BoundEvalMode::Direct`] uses the uncorrected `view.safe_direct()` first and falls
///   back to metered `view.safe_with_clock(clock)` when free-column correction or wide widening
///   is needed.
/// - [`policy::BoundEvalMode::Each`] and [`policy::BoundEvalMode::Asked`] extract metered
///   `view.safe_with_clock(clock)` plus the owned `view.primal_dual()` certificate.
pub fn extract_safe_bounds(
    view: &solve::solution::View<'_>,
    eval_mode: policy::BoundEvalMode,
    clock: &mut clock::DetClock,
) -> Result<VerifiedBounds, VerifyError> {
    match eval_mode {
        policy::BoundEvalMode::SteeringOnly => Ok(VerifiedBounds {
            safe_bound: None,
            primal_dual: None,
        }),
        policy::BoundEvalMode::Direct => {
            let direct = view
                .safe_direct()
                .map_err(|_| VerifyError::SimplexInvariant)?;

            let safe_bound = match direct {
                Some(bound) => Some(bound),
                None => view
                    .safe_with_clock(clock)
                    .map_err(|_| VerifyError::SimplexInvariant)?,
            };

            Ok(VerifiedBounds {
                safe_bound,
                primal_dual: None,
            })
        }
        policy::BoundEvalMode::Each | policy::BoundEvalMode::Asked => {
            let safe_bound = view
                .safe_with_clock(clock)
                .map_err(|_| VerifyError::SimplexInvariant)?;
            let primal_dual = view
                .primal_dual()
                .map_err(|_| VerifyError::SimplexInvariant)?;

            Ok(VerifiedBounds {
                safe_bound,
                primal_dual,
            })
        }
    }
}

/// Verifies an extracted [`cert::PrimalDual`] certificate against `session`, passing `clock`
/// through so any work the simplex verifier meters lands on the search clock.
pub fn verify_primal_dual(
    session: &simplex_session::Session,
    cert: &cert::PrimalDual,
    clock: &mut clock::DetClock,
) -> Result<(), VerifyError> {
    let verified = session.verify_primal_dual_with_clock(cert, clock)?;
    if !verified {
        return Err(VerifyError::PrimalDualRejected);
    }

    Ok(())
}

/// Confirms an exact [`cert::Farkas`] infeasibility proof's binding against `session`
/// in `O(1)` in release builds, and additionally re-verifies the matrix proof under
/// `debug_assertions` inside [`clock::DummyClockGuard`] without charging search ticks to `clock`.
pub fn verify_farkas(
    session: &simplex_session::Session,
    farkas: &cert::Farkas,
    clock: &mut clock::DetClock,
) -> Result<bool, VerifyError> {
    #[cfg(debug_assertions)]
    {
        let mut guard = clock.enter_dummy();
        let ok = session.verify_with_clock(farkas, guard.clock_mut())?;
        let _ = guard.finish();
        if !ok {
            return Err(VerifyError::FarkasRejected);
        }

        Ok(true)
    }

    #[cfg(not(debug_assertions))]
    {
        let _ = clock;
        session.confirm(farkas.binding())?;

        Ok(true)
    }
}

/// Independently verifies exact rational assignments `values` against all bounds and linear
/// constraints in `km`, charging one [`clock::CounterFamily::Propagation`] unit per column and
/// per row nonzero to `clock`: acceptance decisions steer the search, so they are priced.
pub fn verify_exact_rational_candidate(
    km: &model::Model,
    values: &[number::Rational],
    clock: &mut clock::DetClock,
) -> Result<(), VerifyError> {
    if values.len() != km.num_cols() {
        return Err(VerifyError::RationalCandidateInvalid);
    }

    let mut integer_vals: Vec<i128> = Vec::with_capacity(values.len());
    for (col_spec, q) in km.columns().iter().zip(values.iter()) {
        clock.record(clock::CounterFamily::Propagation, 1);
        if col_spec.integrality == column::Integrality::Integer {
            if !q.is_integer() {
                return Err(VerifyError::RationalCandidateInvalid);
            }
            let Some(v) = q.as_i128() else {
                return Err(VerifyError::RationalCandidateInvalid);
            };
            integer_vals.push(v);
        }
        if let Some(x_i128) = q.as_i128() {
            if let domain::Endpoint::Finite(lo) = col_spec.lower
                && x_i128 < i128::from(lo)
            {
                return Err(VerifyError::RationalCandidateInvalid);
            }
            if let domain::Endpoint::Finite(hi) = col_spec.upper
                && x_i128 > i128::from(hi)
            {
                return Err(VerifyError::RationalCandidateInvalid);
            }
        } else {
            let q_big = q.to_big_rational();
            if let domain::Endpoint::Finite(lo) = col_spec.lower
                && q_big < BigRational::from_integer(BigInt::from(lo))
            {
                return Err(VerifyError::RationalCandidateInvalid);
            }
            if let domain::Endpoint::Finite(hi) = col_spec.upper
                && q_big > BigRational::from_integer(BigInt::from(hi))
            {
                return Err(VerifyError::RationalCandidateInvalid);
            }
        }
    }

    let all_int_i128 = integer_vals.len() == values.len();
    if all_int_i128 {
        for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
            let terms = km.linear_terms(row_slot);
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
            );
            let mut acc = Some(0_i128);
            for term in terms {
                let Some(&v) = integer_vals.get(term.column.slot()) else {
                    return Err(VerifyError::RationalCandidateInvalid);
                };
                if v != 0 && term.coeff != 0 {
                    acc = acc.and_then(|a| {
                        i128::from(term.coeff)
                            .checked_mul(v)
                            .and_then(|p| a.checked_add(p))
                    });
                    if acc.is_none() {
                        break;
                    }
                }
            }
            let ok = match acc {
                Some(a) => {
                    let (lo, hi) = row_spec.range.bounds();
                    lo.is_none_or(|l| a >= i128::from(l)) && hi.is_none_or(|h| a <= i128::from(h))
                }
                None => {
                    let mut big_acc = BigInt::zero();
                    for term in terms {
                        let Some(&v) = integer_vals.get(term.column.slot()) else {
                            return Err(VerifyError::RationalCandidateInvalid);
                        };
                        if v != 0 && term.coeff != 0 {
                            big_acc += BigInt::from(term.coeff) * BigInt::from(v);
                        }
                    }
                    let (lo, hi) = row_spec.range.bounds();
                    lo.is_none_or(|l| big_acc >= BigInt::from(l))
                        && hi.is_none_or(|h| big_acc <= BigInt::from(h))
                }
            };
            if !ok {
                return Err(VerifyError::RationalCandidateInvalid);
            }
        }
    } else {
        let mut row_terms: Vec<(usize, i64)> = Vec::new();
        for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
            let terms = km.linear_terms(row_slot);
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
            );
            row_terms.clear();
            row_terms.extend(terms.iter().map(|t| (t.column.slot(), t.coeff)));
            if !lp_verify::verify_linear_row_rational(&row_terms, row_spec.range, values) {
                return Err(VerifyError::RationalCandidateInvalid);
            }
        }
    }

    if all_int_i128 && km.check_candidate(&integer_vals) != model::CandidateVerdict::Satisfied {
        return Err(VerifyError::RationalCandidateInvalid);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_exact::{number, value};
    use milp_simplex::{model as simplex_model, policy as simplex_policy, session, solve};

    use crate::branch::{reduced_costs, trail};
    use crate::kernel::{model, structure};
    use crate::lp_bridge::verify;
    use crate::policy;

    #[test]
    fn steering_and_direct_bound_extraction_leave_search_clock_unchanged() {
        let mut sb = simplex_model::builder::Builder::new();
        let x0 = sb
            .column(simplex_model::column::Bounds::new(0, 5).unwrap())
            .unwrap();
        let (mut sb, _obj) = sb
            .objective(simplex_model::term::Terms::from_values([(x0, 2)]).unwrap())
            .unwrap();
        sb.row(
            simplex_model::term::Terms::from_values([(x0, 1)]).unwrap(),
            domain::Range::AtLeast(3),
        )
        .unwrap();
        let sm = Arc::new(sb.build());

        let sp = simplex_policy::SimplexPolicy {
            bound: simplex_policy::BoundEvaluationPolicy::Direct,
            ..Default::default()
        };
        let mut sess = session::Session::new(Arc::clone(&sm), sp);

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200)))
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
        let pd = match sess.solve_with_clock(req, None, &mut clk).unwrap() {
            solve::Outcome::Optimal(view) => {
                // SteeringOnly skips safe bound reconstruction cleanly.
                let t_steer = clk.spent_sub_ticks();
                let steer = verify::extract_safe_bounds(
                    &view,
                    policy::BoundEvalMode::SteeringOnly,
                    &mut clk,
                )
                .unwrap();
                assert!(steer.safe_bound.is_none());
                assert_eq!(clk.spent_sub_ticks(), t_steer);

                // Direct reconstructs via the uncorrected safe_direct() pass, which needs no work here.
                let direct =
                    verify::extract_safe_bounds(&view, policy::BoundEvalMode::Direct, &mut clk)
                        .unwrap();
                assert!(direct.safe_bound.is_some());
                assert_eq!(clk.spent_sub_ticks(), t_steer);

                view.primal_dual().unwrap()
            }
            _ => panic!("expected optimal test LP"),
        };

        if let Some(pd_cert) = pd {
            let before = clk.spent_sub_ticks();
            verify::verify_primal_dual(&sess, &pd_cert, &mut clk).unwrap();
            assert_eq!(clk.spent_sub_ticks(), before);
        }
    }

    #[test]
    fn rational_verifier_validates_mixed_model_and_charges_its_scan() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 10).unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 1)],
            domain::Range::AtLeast(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let r2 = number::Rational::from_value(value::Value::from_i128(2));
        let r1 = number::Rational::from_value(value::Value::from_i128(1));
        verify::verify_exact_rational_candidate(&km, &[r2, r1], &mut clk).unwrap();
        // Two columns plus one row with two nonzeros.
        assert_eq!(clk.family_count(clock::CounterFamily::Propagation), 4);
        assert!(clk.spent_sub_ticks() > 0);
    }

    #[test]
    fn direct_mode_meters_correction_fallback_and_skips_reduced_cost_correction() {
        let mut sb = simplex_model::builder::Builder::new();
        let w = sb
            .steered(
                simplex_model::column::Bounds::new(-(1 << 20), 1 << 20).unwrap(),
                simplex_model::column::Steering::BOTH,
            )
            .unwrap();
        let x0 = sb
            .column(simplex_model::column::Bounds::new(0, 4).unwrap())
            .unwrap();
        sb.row(
            simplex_model::term::Terms::from_values([(w, 3), (x0, 1)]).unwrap(),
            domain::Range::Equal(0),
        )
        .unwrap();
        let (sb, _) = sb
            .objective(simplex_model::term::Terms::from_values([(w, 1), (x0, 1)]).unwrap())
            .unwrap();
        let sm = Arc::new(sb.build());

        let mut sess = session::Session::new(
            Arc::clone(&sm),
            simplex_policy::SimplexPolicy {
                bound: simplex_policy::BoundEvaluationPolicy::Direct,
                ..Default::default()
            },
        );
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200)))
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);

        let view = match sess.solve_with_clock(req, None, &mut clk).unwrap() {
            solve::Outcome::Optimal(view) => view,
            other => panic!("expected optimal steered LP, got {other:?}"),
        };
        assert_eq!(view.safe_direct().unwrap(), None);

        // extract_safe_reduced_costs returns None immediately when safe_direct() is None,
        // never triggering free-column correction or scanning columns.
        let t_before_rc = clk.spent_sub_ticks();
        let rc = verify::extract_safe_reduced_costs(
            &view,
            &[w, x0],
            &[column::Integrality::Integer; 2],
            policy::BoundEvalMode::Direct,
            &mut clk,
        )
        .unwrap();
        assert!(rc.is_none());
        assert_eq!(clk.spent_sub_ticks(), t_before_rc);
        assert_eq!(clk.family_count(clock::CounterFamily::Correction384), 0);
        assert_eq!(clk.family_count(clock::CounterFamily::CorrectionWide), 0);

        // extract_safe_bounds under Direct meters the fallback correction once onto DetClock.
        let extracted =
            verify::extract_safe_bounds(&view, policy::BoundEvalMode::Direct, &mut clk).unwrap();
        assert!(extracted.safe_bound.is_some());
        let t_after = clk.spent_sub_ticks();
        assert!(t_after > t_before_rc);
        assert!(
            clk.family_count(clock::CounterFamily::Correction384) > 0
                || clk.family_count(clock::CounterFamily::CorrectionWide) > 0
        );

        // A second extract_safe_bounds on the same View does not double-charge DetClock.
        let extracted2 =
            verify::extract_safe_bounds(&view, policy::BoundEvalMode::Direct, &mut clk).unwrap();
        assert_eq!(extracted2.safe_bound, extracted.safe_bound);
        assert_eq!(clk.spent_sub_ticks(), t_after);
    }

    #[test]
    fn filtered_reduced_cost_extraction_preserves_fixings_and_prunes_dominated() {
        // Problem: min x0 + 10 x1 + 2 x2 + 100 x_fixed + 5 x_cont,
        // s.t. x0 >= 1, x1 >= 0, x2 >= 0, x_fixed == 1, x_cont >= 0.
        let mut mb = builder::Builder::new();
        let px0 = mb.add_integer(1, 5).unwrap();
        let px1 = mb.add_binary().unwrap();
        let px2 = mb.add_integer(0, 10).unwrap();
        let pxf = mb.add_integer(1, 1).unwrap();
        let pxc = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(px0, 1), (px1, 1), (px2, 1), (pxf, 1), (pxc, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(px0, 1), (px1, 10), (px2, 2), (pxf, 100), (pxc, 5)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let mut sb = simplex_model::builder::Builder::new();
        let x0 = sb
            .column(simplex_model::column::Bounds::new(1, 5).unwrap())
            .unwrap();
        let x1 = sb
            .column(simplex_model::column::Bounds::new(0, 1).unwrap())
            .unwrap();
        let x2 = sb
            .column(simplex_model::column::Bounds::new(0, 10).unwrap())
            .unwrap();
        let xf = sb
            .column(simplex_model::column::Bounds::new(1, 1).unwrap())
            .unwrap();
        let xc = sb
            .column(simplex_model::column::Bounds::new(0, 10).unwrap())
            .unwrap();
        sb.row(
            simplex_model::term::Terms::from_values([(x0, 1), (x1, 1), (x2, 1), (xf, 1), (xc, 1)])
                .unwrap(),
            domain::Range::AtLeast(2),
        )
        .unwrap();
        let (sb, _) = sb
            .objective(
                simplex_model::term::Terms::from_values([
                    (x0, 1),
                    (x1, 10),
                    (x2, 2),
                    (xf, 100),
                    (xc, 5),
                ])
                .unwrap(),
            )
            .unwrap();
        let sm = Arc::new(sb.build());
        let mut sess = session::Session::new(
            sm,
            simplex_policy::SimplexPolicy {
                bound: simplex_policy::BoundEvaluationPolicy::Direct,
                ..Default::default()
            },
        );
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200)))
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
        let view = match sess.solve_with_clock(req, None, &mut clk).unwrap() {
            solve::Outcome::Optimal(view) => view,
            other => panic!("expected optimal LP, got {other:?}"),
        };
        let col_map = [x0, x1, x2, xf, xc];
        let col_int = [
            column::Integrality::Integer,
            column::Integrality::Integer,
            column::Integrality::Integer,
            column::Integrality::Integer,
            column::Integrality::Continuous,
        ];
        let tr = trail::BranchTrail::from_problem(&prob).unwrap();

        // LP optimal objective = 1 + 100 = 101; nonbasic rc: x1=10, x2=2, xc=5.
        // Cutoff = 105 -> gap = 4: x1 (rc=10, delta=0 < 1) fixes x1<=0; x2 (rc=2, delta=2 < 10) fixes x2<=2.
        let cutoff = number::Rational::from(105_i64);
        let mut clk_all =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let bundle_all = verify::extract_safe_reduced_costs_filtered(
            &view,
            &col_map,
            &col_int,
            policy::BoundEvalMode::Direct,
            None,
            &mut clk_all,
        )
        .unwrap()
        .unwrap();
        let mut clk_filt =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let bundle_filt = verify::extract_safe_reduced_costs_filtered(
            &view,
            &col_map,
            &col_int,
            policy::BoundEvalMode::Direct,
            Some(&cutoff),
            &mut clk_filt,
        )
        .unwrap()
        .unwrap();

        assert!(
            bundle_filt.entries.len() <= bundle_all.entries.len(),
            "filtered entries should exclude fixed/non-tightening columns"
        );
        // Fixed column `xf` must not survive filtered extraction.
        assert!(!bundle_filt.entries.iter().any(|e| e.column == pxf));

        let lp_lb = number::Rational::from_value(bundle_all.lp_bound);
        let mut clk_prop_all =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let fix_all = reduced_costs::ReducedCostFixer::deduce_fixings_from_raw(
            &prob,
            &tr,
            &bundle_all,
            &lp_lb,
            &cutoff,
            structure::global_validity(),
            &mut clk_prop_all,
        );
        let mut clk_prop_filt =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let fix_filt = reduced_costs::ReducedCostFixer::deduce_fixings_from_raw(
            &prob,
            &tr,
            &bundle_filt,
            &lp_lb,
            &cutoff,
            structure::global_validity(),
            &mut clk_prop_filt,
        );
        assert_eq!(fix_filt, fix_all);
        assert!(
            clk_prop_filt.family_count(clock::CounterFamily::Propagation)
                <= clk_prop_all.family_count(clock::CounterFamily::Propagation)
        );

        // Looser cutoff where gap = 250 prevents both x1 (delta=25 >= 1) and x2 (delta=125 >= 10).
        let loose_cutoff = number::Rational::from(351_i64);
        let bundle_none = verify::extract_safe_reduced_costs_filtered(
            &view,
            &col_map,
            &col_int,
            policy::BoundEvalMode::Direct,
            Some(&loose_cutoff),
            &mut clk_filt,
        )
        .unwrap();
        assert!(bundle_none.is_none());

        // Dominated cutoff (< lp_bound = 101) returns None with zero Scan ops charged.
        let mut clk_dom =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let dom_cutoff = number::Rational::from(100_i64);
        let bundle_dom = verify::extract_safe_reduced_costs_filtered(
            &view,
            &col_map,
            &col_int,
            policy::BoundEvalMode::Direct,
            Some(&dom_cutoff),
            &mut clk_dom,
        )
        .unwrap();
        assert!(bundle_dom.is_none());
        assert_eq!(clk_dom.family_count(clock::CounterFamily::Scan), 0);
        assert_eq!(
            verify::ReducedCostMagnitude::from_positive_value(value::Value::from_i128(8)),
            verify::ReducedCostMagnitude::from_rational(number::Rational::from(8_i64)),
        );
    }

    #[test]
    fn per_row_rational_verification_handles_global_lcm_overflow_and_bigint_fallback() {
        let primes: [i64; 36] = [
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83,
            89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
        ];
        let mut mb = builder::Builder::new();
        let mut cols = Vec::with_capacity(primes.len() + 3);
        for _ in 0..(primes.len() + 3) {
            cols.push(
                mb.add_column(
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                )
                .unwrap(),
            );
        }
        // Small disjoint rows whose per-row LCM fits easily in `i128` while global LCM overflows.
        for pair in cols.get(..primes.len()).unwrap_or(&[]).chunks(2) {
            if let [c0, c1] = pair {
                mb.add_linear_domain(
                    vec![(*c0, 1), (*c1, 1)],
                    domain::Range::AtMost(2),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .unwrap();
            }
        }
        // One row with 3 large prime denominators whose product overflows `i128` (~10^39),
        // exercising the per-row BigInt fallback.
        let wide_start = primes.len();
        let wide_cols = [
            *cols.get(wide_start).unwrap(),
            *cols.get(wide_start + 1).unwrap(),
            *cols.get(wide_start + 2).unwrap(),
        ];
        mb.add_linear_domain(
            vec![(wide_cols[0], 1), (wide_cols[1], 1), (wide_cols[2], 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(*cols.first().unwrap(), 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let big_primes: [i128; 3] = [1_000_000_000_039, 1_000_000_000_061, 1_000_000_000_063];
        let mut valid_vals: Vec<number::Rational> = primes
            .iter()
            .map(|&p| number::Rational::new(1_i128, i128::from(p)).unwrap())
            .collect();
        for bp in big_primes {
            valid_vals.push(number::Rational::new(1_i128, bp).unwrap());
        }

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        assert!(verify::verify_exact_rational_candidate(&km, &valid_vals, &mut clk).is_ok());

        // Violate the wide-denominator row (1 + 1/p1 + 1/p2 > 1).
        let mut invalid_vals = valid_vals.clone();
        if let Some(slot) = invalid_vals.get_mut(wide_start) {
            *slot = number::Rational::from(1_i64);
        }
        assert_eq!(
            verify::verify_exact_rational_candidate(&km, &invalid_vals, &mut clk),
            Err(verify::VerifyError::RationalCandidateInvalid)
        );
    }
}
