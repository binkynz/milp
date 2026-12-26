//! Exact deterministic primal presolve coordinator.
//!
//! Coordinates primal fixpoint cleaning, six-phase native indicator handling,
//! clique/implication graph extraction, ranked probing and generalized `O(k log k)`
//! cardinality covering refutation, equality substitution, parallel row/column merging,
//! dual lock fixing, connected component decomposition, LP-free trivial block solving,
//! lossless bidirectional [`postsolve::Postsolve`] emission, and replay verification.
//!
//! All execution is strictly deterministic and metered via [`milp_core::clock::DetClock`]
//! governed by [`milp_model::policy::PresolvePolicy`] without any simplex LP solver dependency.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed
//!   integer programming problems. ORSA Journal on Computing 6(4):445-454.

pub(crate) mod aggregate;
pub(crate) mod clean;
pub(crate) mod clique;
pub mod component;
pub(crate) mod cover;
pub(crate) mod disjunctive;
pub(crate) mod disjunctive_eval;
mod driver;
pub(crate) mod emit;
mod emit_structure;
pub(crate) mod indicator;
mod indicator_shadow;
pub(crate) mod math;
pub(crate) mod pacer;
pub mod postsolve;
pub(crate) mod probing;
mod probing_rank;
pub mod record;
pub(crate) mod reduce;
pub mod replay;
pub(crate) mod rule;
pub(crate) mod trivial;
pub(crate) mod working;

use milp_core::{clock, problem, space};
use milp_model::{ablation, kernel, policy};

pub use clique::CliqueAnalysis;
pub use rule::{
    CostClass, PresolveRule, PresolveRuleRegistry, ReductionYield, RuleContext, RuleStatus,
};

/// Primal presolve execution driver governed by [`policy::PresolvePolicy`].
pub struct Presolve;

impl Presolve {
    /// Executes multi-round primal presolve with smooth effort decay and partial-crush safety.
    pub fn run(
        problem: &problem::Problem,
        policy: policy::PresolvePolicy,
        acceptance: space::Acceptance,
        hold_lowering: Option<&dyn space::hold::HoldLowering>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<record::Outcome, record::PresolveError> {
        Self::run_with_ablation(
            problem,
            policy,
            acceptance,
            hold_lowering,
            cancel,
            &ablation::AblationOverrides::default(),
            clock,
        )
    }

    /// Executes multi-round primal presolve dispatching every live pass through
    /// [`PresolveRuleRegistry`] and honoring per-rule [`ablation::AblationOverrides`].
    pub fn run_with_ablation(
        problem: &problem::Problem,
        policy: policy::PresolvePolicy,
        acceptance: space::Acceptance,
        hold_lowering: Option<&dyn space::hold::HoldLowering>,
        cancel: Option<&clock::CancelToken>,
        ablation: &ablation::AblationOverrides,
        clock: &mut clock::DetClock,
    ) -> Result<record::Outcome, record::PresolveError> {
        if policy.enabled.is_off() {
            return unchanged_outcome(
                problem,
                record::Counts {
                    work_sub_ticks: clock.spent_sub_ticks(),
                    ..record::Counts::default()
                },
                clock,
            );
        }

        if pacer::interrupted(cancel, clock) {
            return unchanged_outcome(problem, record::Counts::default(), clock);
        }

        let ws = working::Working::from_problem(problem, hold_lowering, clock)?;
        let settings = driver::Settings {
            problem,
            policy,
            acceptance,
            cancel,
            ablation,
        };
        driver::Driver::new(settings, ws).run(clock)
    }
}

fn unchanged_outcome(
    problem: &problem::Problem,
    counts: record::Counts,
    clock: &mut clock::DetClock,
) -> Result<record::Outcome, record::PresolveError> {
    let initial_km = kernel::model::Model::from_problem(problem)
        .map_err(|_| record::PresolveError::ArithmeticOverflow)?;
    let initial_struct = kernel::structure::Structure::extract_from_model(&initial_km, clock);
    Ok(record::Outcome::Unchanged {
        postsolve: Box::new(postsolve::Postsolve::identity().with_reduced(problem)),
        structure: Box::new(initial_struct),
        counts,
    })
}

fn presolve_pass_sub_ticks(nnz: usize, mult: u64, effort_factor: u32) -> u64 {
    math::presolve_work_base(nnz)
        .saturating_mul(mult)
        .saturating_mul(u64::from(effort_factor.max(1)))
        .saturating_mul(64)
        .max(mult.saturating_mul(1_048_576))
}

fn stop_reason_now(cancel: Option<&clock::CancelToken>) -> clock::StopReason {
    if clock::CancelToken::any_cancelled(cancel) {
        clock::StopReason::Cancelled
    } else {
        // Either the outer frame or an inner rule frame reached its deterministic work limit.
        clock::StopReason::WorkLimit
    }
}

fn infeasible_outcome(
    ws: &working::Working,
    contradiction: record::Contradiction,
    sub_ticks: u64,
) -> record::Outcome {
    let mut counts = ws.log.counts;
    counts.work_sub_ticks = sub_ticks;
    record::Outcome::Infeasible {
        contradiction,
        records: ws.log.records.clone(),
        counts,
    }
}

#[cfg(test)]
mod tests;
