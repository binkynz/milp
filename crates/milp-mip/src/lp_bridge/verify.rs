//! Clock-isolated exact dual, Farkas, primal-dual, and rational candidate
//! verification helpers enforcing `SteeringOnly` vs. `safe_direct()` contracts.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Zero as _};
use thiserror::Error;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::column;
use milp_exact::{number, rational, value};
use milp_simplex::session::basis as simplex_basis;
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
    pub abs_rc: number::Rational,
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

/// Extracts exact safe lower bounds paired with nonbasic reduced costs inside a
/// [`clock::DummyClockGuard`], returning `Ok(None)` under [`policy::BoundEvalMode::SteeringOnly`]
/// or whenever exact reduced-cost certification cannot certify without free-column correction.
///
/// Caller populates `session_lower`/`session_upper` on each returned entry from the session's
/// active box bounds.
pub fn extract_safe_reduced_costs(
    view: &solve::solution::View<'_>,
    col_map: &[simplex_model::column::Id],
    eval_mode: policy::BoundEvalMode,
    clock: &mut clock::DetClock,
) -> Result<Option<RawReducedCostBundle>, VerifyError> {
    if eval_mode == policy::BoundEvalMode::SteeringOnly {
        return Ok(None);
    }

    let guard = clock.enter_dummy();
    let res = (|| -> Result<Option<RawReducedCostBundle>, VerifyError> {
        if view
            .safe_direct()
            .map_err(|_| VerifyError::SimplexInvariant)?
            .is_none()
        {
            return Ok(None);
        }
        let Some(lp_bound) = view.safe().map_err(|_| VerifyError::SimplexInvariant)? else {
            return Ok(None);
        };
        let zero = BigRational::zero();
        let mut entries = Vec::new();
        for (slot, &sid) in col_map.iter().enumerate() {
            let expected_side = match view.status(sid) {
                Some(simplex_basis::Status::Lower) => domain::Side::Lower,
                Some(simplex_basis::Status::Upper) => domain::Side::Upper,
                None | Some(simplex_basis::Status::Basic) => continue,
            };
            let Some(rc) = view
                .safe_reduced_cost(sid)
                .map_err(|_| VerifyError::SimplexInvariant)?
            else {
                continue;
            };
            let rc_rat = number::Rational::from_value(rc.value());
            let rc_br = rc_rat.to_big_rational();
            let abs_rc = match expected_side {
                domain::Side::Lower if rc_br > zero => rc_rat,
                domain::Side::Upper if rc_br < zero => number::Rational::from_big(-rc_br),
                _ => continue,
            };
            let Ok(slot_u32) = u32::try_from(slot) else {
                continue;
            };
            entries.push(RawReducedCost {
                column: column::Id::new(slot_u32),
                anchor_side: expected_side,
                session_lower: 0,
                session_upper: 0,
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
    })();
    let _ = guard.finish();

    res
}

/// Extracts exact safe lower bounds from `view` honoring [`policy::BoundEvalMode`]:
///
/// - [`policy::BoundEvalMode::SteeringOnly`] skips exact safe reconstruction completely.
/// - [`policy::BoundEvalMode::Direct`] uses `view.safe_direct()` inside [`clock::DummyClockGuard`]
///   first and falls back to metered `view.safe_with_clock(clock)` when free-column correction or
///   wide widening is needed.
/// - [`policy::BoundEvalMode::Each`] and [`policy::BoundEvalMode::Asked`] extract metered
///   `view.safe_with_clock(clock)` plus owned `view.primal_dual()` inside
///   [`clock::DummyClockGuard`].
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
            let guard = clock.enter_dummy();
            let direct = view
                .safe_direct()
                .map_err(|_| VerifyError::SimplexInvariant)?;
            let _ = guard.finish();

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
            let guard = clock.enter_dummy();
            let primal_dual = view
                .primal_dual()
                .map_err(|_| VerifyError::SimplexInvariant)?;
            let _ = guard.finish();

            Ok(VerifiedBounds {
                safe_bound,
                primal_dual,
            })
        }
    }
}

/// Verifies an extracted [`cert::PrimalDual`] certificate against `session`
/// inside [`clock::DummyClockGuard`] so verification never alters search `clock`.
pub fn verify_primal_dual(
    session: &simplex_session::Session,
    cert: &cert::PrimalDual,
    clock: &mut clock::DetClock,
) -> Result<(), VerifyError> {
    let mut guard = clock.enter_dummy();
    let verified = session.verify_primal_dual_with_clock(cert, guard.clock_mut())?;
    let _ = guard.finish();
    if !verified {
        return Err(VerifyError::PrimalDualRejected);
    }

    Ok(())
}

/// Verifies an exact [`cert::Farkas`] infeasibility proof against `session`
/// inside [`clock::DummyClockGuard`] without charging search ticks to `clock`.
pub fn verify_farkas(
    session: &simplex_session::Session,
    farkas: &cert::Farkas,
    clock: &mut clock::DetClock,
) -> Result<bool, VerifyError> {
    let mut guard = clock.enter_dummy();
    let ok = session.verify_with_clock(farkas, guard.clock_mut())?;
    let _ = guard.finish();
    if !ok {
        return Err(VerifyError::FarkasRejected);
    }

    Ok(true)
}

/// Independently verifies exact rational assignments `values` against all linear
/// constraints, indicators, and cardinalities in `km` inside [`clock::DummyClockGuard`].
pub fn verify_exact_rational_candidate(
    km: &model::Model,
    values: &[number::Rational],
    clock: &mut clock::DetClock,
) -> Result<(), VerifyError> {
    let mut guard = clock.enter_dummy();
    if values.len() != km.num_cols() {
        let _ = guard.finish();
        return Err(VerifyError::RationalCandidateInvalid);
    }

    let mut integer_vals: Vec<i128> = Vec::with_capacity(values.len());
    let mut common_den = BigInt::one();
    for (col_spec, q) in km.columns().iter().zip(values.iter()) {
        guard
            .clock_mut()
            .record(clock::CounterFamily::Propagation, 1);
        if col_spec.integrality == column::Integrality::Integer {
            if !q.is_integer() {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
            let Some(v) = q.as_i128() else {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            };
            integer_vals.push(v);
        } else if !q.is_zero() && !q.is_integer() {
            if let Some((_, d)) = q.as_ratio_i128() {
                let d_big = BigInt::from(d);
                if !(&common_den % &d_big).is_zero() {
                    common_den = rational::Rational::lcm(&common_den, &d_big);
                }
            } else {
                let r = q.to_big_rational();
                let d = r.denom();
                if !(&common_den % d).is_zero() {
                    common_den = rational::Rational::lcm(&common_den, d);
                }
            }
        }
        if let Some(x_i128) = q.as_i128() {
            if let domain::Endpoint::Finite(lo) = col_spec.lower
                && x_i128 < i128::from(lo)
            {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
            if let domain::Endpoint::Finite(hi) = col_spec.upper
                && x_i128 > i128::from(hi)
            {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
        } else {
            let q_big = q.to_big_rational();
            if let domain::Endpoint::Finite(lo) = col_spec.lower
                && q_big < BigRational::from_integer(BigInt::from(lo))
            {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
            if let domain::Endpoint::Finite(hi) = col_spec.upper
                && q_big > BigRational::from_integer(BigInt::from(hi))
            {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
        }
    }

    let all_int_i128 = integer_vals.len() == values.len();
    if all_int_i128 {
        for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
            let terms = km.linear_terms(row_slot);
            guard.clock_mut().record(
                clock::CounterFamily::Propagation,
                u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
            );
            let mut acc = Some(0_i128);
            for term in terms {
                let Some(&v) = integer_vals.get(term.column.slot()) else {
                    let _ = guard.finish();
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
                            let _ = guard.finish();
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
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
        }
    } else {
        let scaled: Vec<BigInt> = values
            .iter()
            .map(|q| {
                if q.is_zero() {
                    BigInt::zero()
                } else if let Some(n) = q.as_i128() {
                    &common_den * n
                } else if let Some((n, d)) = q.as_ratio_i128() {
                    (&common_den / d) * n
                } else {
                    let r = q.to_big_rational();
                    (&common_den / r.denom()) * r.numer()
                }
            })
            .collect();

        for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
            let terms = km.linear_terms(row_slot);
            guard.clock_mut().record(
                clock::CounterFamily::Propagation,
                u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
            );
            let mut acc = BigInt::zero();
            for term in terms {
                let Some(sx) = scaled.get(term.column.slot()) else {
                    let _ = guard.finish();
                    return Err(VerifyError::RationalCandidateInvalid);
                };
                if !sx.is_zero() && term.coeff != 0 {
                    acc += sx * term.coeff;
                }
            }
            let (lo, hi) = row_spec.range.bounds();
            if let Some(l) = lo
                && acc < &common_den * l
            {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
            if let Some(h) = hi
                && acc > &common_den * h
            {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
        }
    }

    if all_int_i128 && km.check_candidate(&integer_vals) != model::CandidateVerdict::Satisfied {
        let _ = guard.finish();
        return Err(VerifyError::RationalCandidateInvalid);
    }

    let _ = guard.finish();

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

    use crate::kernel::model;
    use crate::lp_bridge::verify;
    use crate::policy;

    #[test]
    fn dummy_clock_guard_keeps_search_clock_invariant_across_verification() {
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

                // Direct reconstructs via safe_direct() inside DummyClockGuard without shifting clock!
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
    fn rational_verifier_validates_mixed_model_inside_dummy_clock() {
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
        assert_eq!(clk.spent_sub_ticks(), 0);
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
        // never triggering unmetered free-column correction inside DummyClockGuard.
        let t_before_rc = clk.spent_sub_ticks();
        let rc = verify::extract_safe_reduced_costs(
            &view,
            &[w, x0],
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
}
