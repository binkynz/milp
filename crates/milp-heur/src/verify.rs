//! Shared exact incumbent verification, LP continuous completion, and
//! deterministic coordinate rounding helpers.
//!
//! Ensures every heuristic candidate satisfies exact column domains,
//! integrality, linear rows, indicators, and cardinalities in arbitrary-precision
//! exact arithmetic before entering the incumbent pool.

use milp_core::{clock, domain, invariant, problem};
use milp_exact::number;
use milp_model::kernel::{model, trail};
use milp_model::lp_bridge::{basis, completion};
use milp_model::policy;

use crate as heur;

pub(crate) mod check;
pub(crate) mod completion_stage;
mod objective;

pub use self::check::{
    pure_integer_rows_satisfied, verify_integer_values, verify_rational_candidate,
};
pub use self::completion_stage::{
    PendingSkeleton, RootPropagationSnapshot, objective_coeffs_ops, trail_setup_ops,
};
pub use self::objective::{
    box_bounds_i64, clamp_i64_to_box, col_bounds_i64, evaluate_all_objectives,
    evaluate_level_objective_exact, has_continuous_columns, in_endpoint_box_i64,
    initial_integer_seed_in_box, objective_coeffs_f64, objective_coeffs_f64_at,
    objective_coeffs_i64, objective_coeffs_i64_at, relaxation_values, round_f64_in_box,
    sync_trail_into_lp,
};

/// Exact fallback finite clamp for unbounded integer seed construction (`-10^9`).
pub const FREE_SEED_LOWER: i64 = milp_model::kernel::dive::FREE_SEED_LOWER;
/// Exact fallback finite clamp for unbounded integer seed construction (`10^9`).
pub const FREE_SEED_UPPER: i64 = milp_model::kernel::dive::FREE_SEED_UPPER;

/// How a budgeted completion attempt ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttemptEnd {
    /// Answered (point, infeasible, or a failure more work would not fix).
    Settled,
    /// Stopped on its work budget.
    Expired,
}

/// A completion attempt stopped on its budget, resumable from the basis it reached.
#[derive(Clone, Debug)]
pub struct PendingCompletion {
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
pub struct CompletionAccount {
    expected_sub_ticks: u64,
    pending: Option<PendingCompletion>,
}

impl CompletionAccount {
    /// Work to grant an attempt on a skeleton that already invested `invested_sub_ticks`.
    pub fn grant_sub_ticks(&self, seed_sub_ticks: u64, invested_sub_ticks: u64) -> u64 {
        self.expected_sub_ticks
            .saturating_sub(invested_sub_ticks)
            .max(seed_sub_ticks)
            .max(invested_sub_ticks)
            .max(1)
    }

    /// Records an attempt on a skeleton that had invested `invested_sub_ticks` before spending
    /// `spent_sub_ticks`; a settled attempt's total is a measured completion cost.
    pub fn record(&mut self, invested_sub_ticks: u64, spent_sub_ticks: u64, end: AttemptEnd) {
        if end == AttemptEnd::Settled {
            let total = invested_sub_ticks.saturating_add(spent_sub_ticks);
            self.expected_sub_ticks = self.expected_sub_ticks.max(total);
        }
    }

    /// Parks an expired attempt so the next attempt resumes it.
    pub fn park(&mut self, pending: PendingCompletion) {
        self.pending = Some(pending);
    }

    /// Takes the parked attempt, if any.
    pub fn take_pending(&mut self) -> Option<PendingCompletion> {
        self.pending.take()
    }

    /// The parked attempt when it can resume here: a reduced-LP basis resumes anywhere, a
    /// working-LP basis only with a live LP.
    pub fn resumable(&self, has_live_lp: bool) -> Option<&PendingCompletion> {
        self.pending
            .as_ref()
            .filter(|p| has_live_lp || matches!(p.basis, CompletionBasis::Cold(_)))
    }

    /// Adopts `other`'s measurement and, when this account has none parked, its parked attempt.
    pub fn adopt(&mut self, other: Self) {
        self.expected_sub_ticks = self.expected_sub_ticks.max(other.expected_sub_ticks);
        if self.pending.is_none() {
            self.pending = other.pending;
        }
    }
}

/// Result of one [`completion_stage::skeleton::complete_pending_skeleton`] attempt.
pub(crate) struct SkeletonCompletion {
    pub(crate) candidate: Option<heur::PrimalCandidate>,
    pub(crate) end: AttemptEnd,
    /// Basis an expired re-solve reached.
    pub(crate) resume_basis: Option<CompletionBasis>,
}

/// Basis a budget-stopped completion reached, by the LP it ran on.
#[derive(Clone, Debug)]
pub enum CompletionBasis {
    /// The caller's working LP with the integers fixed on its trail.
    Working(basis::BasisState),
    /// The skeleton's reduced continuous LP.
    Cold(completion::ColdCompletionBasis),
}

/// Fixes integer variables from `vals` and completes continuous variables via
/// metered exact LP completion (`try_solve_exact_completion_resumable`), verifying all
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
        completion_stage::CompletionTarget::new(source, rule, false, 0),
        cancel,
        clock,
    )
}

/// Applies `literal` as a trail decision, returning `Ok(true)` if consistent,
/// `Ok(false)` on conflict, or a loud [`invariant::Error`] on trail errors.
pub(crate) fn push_decision_checked(
    tr: &mut trail::Trail,
    literal: trail::Literal,
    site: &'static &'static str,
) -> Result<bool, invariant::Error> {
    match tr.push_decision(literal) {
        Ok(trail::TightenOutcome::Conflict) => Ok(false),
        Ok(trail::TightenOutcome::Tightened | trail::TightenOutcome::Unchanged) => Ok(true),
        Err(_) => Err(invariant::Error::new(site)),
    }
}

/// Applies `literal` as a trail propagation, returning `Ok(true)` if consistent,
/// `Ok(false)` on conflict, or a loud [`invariant::Error`] on trail errors.
pub(crate) fn propagate_literal_checked(
    tr: &mut trail::Trail,
    literal: trail::Literal,
    reason: trail::TrailReason,
    site: &'static &'static str,
) -> Result<bool, invariant::Error> {
    match tr.propagate(literal, reason) {
        Ok(trail::TightenOutcome::Conflict) => Ok(false),
        Ok(trail::TightenOutcome::Tightened | trail::TightenOutcome::Unchanged) => Ok(true),
        Err(_) => Err(invariant::Error::new(site)),
    }
}

/// Outcome of attempting exact LP completion on an integer skeleton.
#[derive(Debug)]
pub(crate) enum CompletionOutcome {
    /// Verified primal feasible candidate.
    Candidate(heur::PrimalCandidate),
    /// Completion proved the fixed integer skeleton infeasible.
    Infeasible,
    /// Completion stopped without proving infeasibility (budget, pivot cap, or cancel).
    Undecided,
}

pub(crate) fn complete_and_verify_target(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: completion_stage::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    Ok(
        match complete_and_verify_outcome(km, vals, lp_policy, target, cancel, clock)? {
            CompletionOutcome::Candidate(cand) => Some(cand),
            CompletionOutcome::Infeasible | CompletionOutcome::Undecided => None,
        },
    )
}

pub(crate) fn complete_and_verify_outcome(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: completion_stage::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<CompletionOutcome, heur::HeurError> {
    if vals.len() != km.num_cols() {
        return Ok(CompletionOutcome::Infeasible);
    }

    if !pure_integer_rows_satisfied(km, vals, clock) {
        return Ok(CompletionOutcome::Infeasible);
    }

    if !has_continuous_columns(km) {
        return Ok(
            match check::verify_integer_values_at(
                km,
                vals,
                target.active_slot,
                target.source,
                target.rule,
                clock,
            )? {
                Some(cand) => CompletionOutcome::Candidate(cand),
                None => CompletionOutcome::Infeasible,
            },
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
        completion_stage::completion_budgets(km, lp_policy, target.work_cap_override_sub_ticks);
    let req = completion::CompletionRequest::new(km, &fixed, lp_policy)
        .with_objective(target.active_slot);
    let status = completion::try_solve_exact_completion_resumable(
        &req,
        completion::CompletionBudget {
            work_cap,
            pivot_cap,
        },
        None,
        cancel,
        clock,
    )?
    .status;

    match status {
        completion::CompletionStatus::OptimalExact { values } => {
            match check::verify_rational_candidate_at(
                km,
                None,
                values,
                completion_stage::CompletionTarget::new(
                    target.source,
                    target.rule,
                    false,
                    target.active_slot,
                ),
                clock,
            )? {
                Some(cand) => Ok(CompletionOutcome::Candidate(cand)),
                // The exact LP completion already solved the fixed-integer subproblem to
                // optimality in rational arithmetic; if exact verification rejects that
                // candidate, retrying the same integer skeleton cannot produce a valid point.
                None => Ok(CompletionOutcome::Infeasible),
            }
        }
        completion::CompletionStatus::Infeasible => Ok(CompletionOutcome::Infeasible),
        completion::CompletionStatus::Undecided => Ok(CompletionOutcome::Undecided),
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

    let (work_cap, pivot_cap) = completion_stage::completion_budgets(km, lp_policy, None);
    let req = completion::CompletionRequest::new(km, fixed, lp_policy).with_objective(0);
    let status = completion::try_solve_exact_completion_resumable(
        &req,
        completion::CompletionBudget {
            work_cap,
            pivot_cap,
        },
        None,
        cancel,
        clock,
    )?
    .status;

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

/// The value as an `i64` when it is integral and fits.
#[must_use]
pub(crate) fn rational_to_i64(value: &number::Rational) -> Option<i64> {
    value.as_i128().and_then(|v| i64::try_from(v).ok())
}

/// The neighbor of `cand_val` toward `lp_v`, or the one on its other side when the box ends there.
#[must_use]
pub(crate) fn alternative_value(cand_val: i64, lp_v: f64, lo: i64, hi: i64) -> i64 {
    let toward = if lp_v >= cand_val as f64 {
        cand_val.saturating_add(1)
    } else {
        cand_val.saturating_sub(1)
    }
    .clamp(lo, hi);
    if toward != cand_val {
        return toward;
    }

    if cand_val > lo {
        cand_val.saturating_sub(1)
    } else {
        cand_val.saturating_add(1)
    }
    .clamp(lo, hi)
}

/// Value at which `lit` fixes a binary column, or `None` when it leaves the column free.
#[must_use]
pub(crate) const fn binary_literal_value(lit: trail::Literal) -> Option<i64> {
    match (lit.side, lit.value) {
        (domain::Side::Lower, 1) => Some(1),
        (domain::Side::Upper, 0) => Some(0),
        _ => None,
    }
}
#[cfg(test)]
mod tests {

    use milp_core::{clock, problem, util};
    use milp_exact::number;
    use milp_model::kernel::model;
    use milp_model::policy;

    use crate as heur;
    use crate::row_eval;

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
            let cap = super::completion_stage::setup::initial_propagation_cap_sub_ticks(&clk, &km);
            let nnz = util::sat_u64(km.total_nnz());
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

        let (work_cap, pivot_cap) = super::completion_stage::completion_budgets(&km, &lp_pol, None);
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
        super::completion_stage::skeleton::rank_skeletons_by_int_obj(&km, 1, &mut skels, &mut clk);
        assert_eq!(
            skels.first().map(|s| s.values.as_slice()),
            Some(&[0, 1, 0][..])
        );
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let top = skels.first().expect("top");
        let cand = super::completion_stage::skeleton::complete_pending_skeleton(
            &km,
            top,
            crate::verify::completion_stage::skeleton::SkeletonCompletionCtx {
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
    fn warm_completion_activates_skeleton_objective_slot_and_restores_session() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_continuous(0_i64, 10_i64).expect("y");
        // Level 0 minimizes +y (optimal y = 0).
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, 1_i64), (y, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl0");
        // Level 1 minimizes -y (optimal y = 10).
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, 1_i64), (y, -1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl1");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = milp_model::lp_bridge::session::LpSession::from_kernel_model(&km, lp_pol)
            .expect("lp session");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let req = milp_model::lp_bridge::session::LpRequest::from_policy(&lp_pol);
        // Solve initially on level 0.
        let out0 = lp.solve(req, None, &mut clk).expect("solve lvl0");
        assert!(matches!(
            out0,
            milp_model::lp_bridge::session::LpOutcome::Optimal { .. }
        ));

        let skel = super::PendingSkeleton {
            values: vec![0, 0],
            source: heur::CandidateSource::Rounding,
            rule: Some(heur::RuleFamily::Rounding),
            active_slot: 1,
        };
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let cand = super::completion_stage::skeleton::complete_pending_skeleton(
            &km,
            &skel,
            super::completion_stage::skeleton::SkeletonCompletionCtx {
                lp_policy: &lp_pol,
                live_lp: Some(&mut lp),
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
        // Level 1 minimizes -y, so warm completion must pick y = 10 (obj = -10), not y = 0.
        assert_eq!(cand.values.get(1), Some(&number::Rational::from(10_i64)));
        assert_eq!(cand.objective, number::Rational::from(-10_i64));

        // Subsequent solve on live_lp must still use level 0 (+y => optimal objective 0).
        let out_after = lp.solve(req, None, &mut clk).expect("solve restored lvl0");
        match out_after {
            milp_model::lp_bridge::session::LpOutcome::Optimal {
                objective_approx, ..
            } => {
                assert!(objective_approx.abs() < 1e-6);
            }
            other => panic!("expected restored level-0 optimal, got {other:?}"),
        }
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
            let mut expected =
                num_rational::BigRational::from_integer(num_bigint::BigInt::from(spec.offset));
            for term in km.level_terms(0) {
                if let Some(val) = vals.get(term.column.slot()) {
                    expected += val.to_big_rational() * num_bigint::BigInt::from(term.coeff);
                }
            }
            let got = super::evaluate_level_objective_exact(&km, 0, &vals);
            assert_eq!(got, number::Rational::from_big(expected), "n={n}");
        }
    }
}
