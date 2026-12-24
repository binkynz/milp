//! Exact dual, Farkas, primal-dual, and rational candidate verification helpers enforcing
//! `SteeringOnly` vs. `safe_direct()` contracts.
//!
//! Verification that decides acceptance (rational candidates, reduced-cost extraction) is charged
//! to the caller's clock. The debug-build Farkas, bound and cutoff re-verifications are not
//! charged, because a check that only runs with `debug_assertions` must not make debug and release
//! builds charge different work; primal-dual certificate re-verification is muted inside the
//! simplex crate.

use thiserror::Error;

use milp_core::clock;
use milp_exact::number;
use milp_simplex::{bound, cert, session as simplex_session, solve};

use crate::policy;

mod candidate;
mod reduced_cost;
pub use self::candidate::{
    IndicatorCardCheck, check_indicators_and_cardinalities_exact, verify_exact_rational_candidate,
};
pub use self::reduced_cost::{
    REDUCED_COST_ZERO_TOL, RawReducedCost, RawReducedCostBundle, ReducedCostMagnitude,
    compute_safe_gap_f64, compute_safe_integer_delta, extract_safe_reduced_costs,
    extract_safe_reduced_costs_filtered,
};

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
    #[error("simplex invariant verification failed during safe bound reconstruction: {error}")]
    SimplexInvariant {
        /// Broken engine invariant.
        #[from]
        error: simplex_session::InvariantError,
    },
    /// Verified Farkas certificate did not confirm dual infeasibility.
    #[error("Farkas certificate failed exact verification check")]
    FarkasRejected,
    /// Dual bound certificate failed exact verification check.
    #[error("dual bound certificate failed exact verification check")]
    BoundRejected,
    /// Cutoff certificate failed exact verification check.
    #[error("cutoff certificate failed exact verification check")]
    CutoffRejected,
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

/// Extracts exact safe lower bounds from `view` honoring [`policy::BoundEvalMode`]:
///
/// - [`policy::BoundEvalMode::SteeringOnly`] skips exact safe reconstruction completely.
/// - [`policy::BoundEvalMode::Direct`] uses the uncorrected `view.safe_direct()` first and falls
///   back to metered `view.safe_repaired_with_clock(clock)` when a reduced cost rests on a
///   steering side.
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
            let direct = view.safe_direct()?;

            let safe_bound = match direct {
                Some(bound) => Some(bound),
                None => view.safe_repaired_with_clock(clock)?,
            };

            Ok(VerifiedBounds {
                safe_bound,
                primal_dual: None,
            })
        }
        policy::BoundEvalMode::Each | policy::BoundEvalMode::Asked => {
            let safe_bound = view.safe_with_clock(clock)?;
            let primal_dual = view.primal_dual()?;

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

/// Confirms an exact [`cert::DualBound`] proof's binding against `session` in `O(1)` in release
/// builds, and additionally re-verifies the matrix proof under `debug_assertions`.
pub fn verify_bound(
    session: &simplex_session::Session,
    proved: &cert::DualBound,
) -> Result<(), VerifyError> {
    session.confirm(proved.binding())?;
    #[cfg(debug_assertions)]
    if !session.verify_bound(proved)? {
        return Err(VerifyError::BoundRejected);
    }

    Ok(())
}

/// Confirms an exact [`cert::Cutoff`] proof's binding against `session` in `O(1)` in release
/// builds, and additionally re-verifies the matrix proof under `debug_assertions`.
pub fn verify_cutoff(
    session: &simplex_session::Session,
    cutoff: &cert::Cutoff,
) -> Result<(), VerifyError> {
    session.confirm(cutoff.binding())?;
    #[cfg(debug_assertions)]
    if !session.verify_cutoff(cutoff)? {
        return Err(VerifyError::CutoffRejected);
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

    use crate::kernel::model;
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
    fn direct_mode_steps_multipliers_of_columns_open_above_and_keeps_their_reduced_costs() {
        // Each multiplier is one over an odd coefficient; those that round up leave their column a
        // reduced cost below zero, where the column has no upper side.
        let mut sb = simplex_model::builder::Builder::new();
        let open = simplex_model::column::Steering::of(
            simplex_model::column::SideRole::Owned,
            simplex_model::column::SideRole::Steering,
        );
        let (mut ids, mut costs) = (Vec::new(), Vec::new());
        for coefficient in [3, 5, 7, 11, 13] {
            let [x, z] = [1, 5].map(|cost| {
                let bounds = simplex_model::column::Bounds::new(0, 1 << 20).unwrap();
                let id = sb.steered(bounds, open).unwrap();
                ids.push(id);
                costs.push((id, cost));
                id
            });
            sb.row(
                simplex_model::term::Terms::from_values([(x, coefficient), (z, 1)]).unwrap(),
                domain::Range::AtLeast(coefficient),
            )
            .unwrap();
        }
        let (sb, _) = sb
            .objective(simplex_model::term::Terms::from_values(costs).unwrap())
            .unwrap();
        let mut sess = session::Session::new(
            Arc::new(sb.build()),
            simplex_policy::SimplexPolicy::default(),
        );
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200)))
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
        let view = match sess.solve_with_clock(req, None, &mut clk).unwrap() {
            solve::Outcome::Optimal(view) => view,
            other => panic!("expected an optimum, got {other:?}"),
        };
        assert_eq!(view.safe_direct().unwrap(), None);

        let extracted =
            verify::extract_safe_bounds(&view, policy::BoundEvalMode::Direct, &mut clk).unwrap();
        // The optimum is 5; a stepped bound lies just below it.
        let bound = extracted.safe_bound.unwrap().value();
        assert_eq!(bound.ceil(), Some(5));
        assert!(bound.approximate() > 5.0 - 1e-9);
        assert_eq!(clk.family_count(clock::CounterFamily::Correction384), 0);
        assert_eq!(clk.family_count(clock::CounterFamily::CorrectionWide), 0);

        let bundle = verify::extract_safe_reduced_costs(
            &view,
            &ids,
            &[column::Integrality::Integer; 10],
            policy::BoundEvalMode::Direct,
            &mut clk,
        )
        .unwrap()
        .unwrap();
        let columns: Vec<_> = bundle.entries.iter().map(|entry| entry.column).collect();
        assert_eq!(columns, [1, 3, 5, 7, 9].map(column::Id::new));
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

    #[test]
    fn verify_exact_rational_candidate_checks_indicators_and_cardinalities_on_mixed_model() {
        let mut mb = builder::Builder::new();
        let b = mb.add_binary().unwrap();
        let c = mb.add_binary().unwrap();
        let x = mb.add_continuous(0, 10).unwrap();
        mb.add_indicator_domain(
            b,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::If,
            vec![(x, 1)],
            domain::Range::AtLeast(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_cardinality(
            [b, c],
            constraint::CardinalitySense::AtMost,
            1,
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        let km = model::Model::from_problem(&mb.build().unwrap()).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        // Indicator violated on mixed model (b=1, c=0, x=2.5 < 5).
        let bad_ind = [
            number::Rational::from(1_i64),
            number::Rational::from(0_i64),
            number::Rational::new(5_i128, 2_i128).unwrap(),
        ];
        assert_eq!(
            verify::verify_exact_rational_candidate(&km, &bad_ind, &mut clk),
            Err(verify::VerifyError::RationalCandidateInvalid)
        );

        // Cardinality violated on mixed model (b=1, c=1, x=6.5).
        let bad_card = [
            number::Rational::from(1_i64),
            number::Rational::from(1_i64),
            number::Rational::new(13_i128, 2_i128).unwrap(),
        ];
        assert_eq!(
            verify::verify_exact_rational_candidate(&km, &bad_card, &mut clk),
            Err(verify::VerifyError::RationalCandidateInvalid)
        );

        // Satisfies both indicator and cardinality (b=1, c=0, x=5.5).
        let good = [
            number::Rational::from(1_i64),
            number::Rational::from(0_i64),
            number::Rational::new(11_i128, 2_i128).unwrap(),
        ];
        assert!(verify::verify_exact_rational_candidate(&km, &good, &mut clk).is_ok());
    }
}
