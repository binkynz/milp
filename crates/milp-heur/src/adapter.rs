//! Per-rule [`heur::PrimalHeuristic`] execution adapters and mixed-integer
//! completion-budget utilities shared across heuristic portfolio stages.
//!
//! Dispatches any [`heur::RuleFamily`] against cached kernel structural graphs,
//! shared lowered models, warm LP bases, and optional live simplex sessions
//! while charging deterministic work cleanly via [`milp_core::clock::DetClock`].
//!
//! # References
//!
//! - Timo Berthold (2006). Primal Heuristics for Mixed Integer Programs.
//!   Diploma thesis, Technische Universitat Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis,
//!   Technische Universitat Berlin.

pub(crate) mod context;
mod dispatch;

use std::sync::Arc;

use milp_core::clock;
use milp_model::kernel::{regime, structure};
use milp_model::policy;

pub use self::context::{SIBLING_COMPLETION_MIN_WU, sibling_completion_cap_for_policy};
use crate as heur;
use crate::{neighborhood, pool, submip, verify};

/// Per-rule [`heur::PrimalHeuristic`] adapter dispatching any [`heur::RuleFamily`].
#[derive(Clone, Debug)]
pub struct RuleAdapter {
    rule: heur::RuleFamily,
    lp_policy: policy::LpBridgePolicy,
}

impl RuleAdapter {
    /// Creates an adapter for `rule` configured with `lp_policy`.
    #[must_use]
    pub const fn new(rule: heur::RuleFamily, lp_policy: policy::LpBridgePolicy) -> Self {
        Self { rule, lp_policy }
    }

    fn run_with_shared(
        &self,
        st: &structure::Structure,
        pool: &pool::CandidatePool,
        input: heur::HeurRunInput<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<heur::HeurOutcome, heur::HeurError> {
        self.run_with_basis_outcome(
            st,
            pool,
            input,
            context::SharedLpArtifacts::empty(if input.incumbent.is_some() {
                regime::IncumbentState::Present
            } else {
                regime::IncumbentState::Absent
            }),
            context::RunControl {
                cancel,
                sub_presolver: None,
                sub_solver: None,
            },
            clock,
        )
        .map(|res| res.outcome)
    }

    fn run_with_basis_outcome(
        &self,
        st: &structure::Structure,
        pool: &pool::CandidatePool,
        input: heur::HeurRunInput<'_>,
        artifacts: context::SharedLpArtifacts<'_>,
        ctrl: context::RunControl<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<heur::HeurExecResult, heur::HeurError> {
        let mut frame = clock.push_frame(input.budget.as_cap());
        if frame.is_expired() || clock::CancelToken::any_cancelled(ctrl.cancel) {
            let _ = frame.finish();
            return Ok(heur::HeurExecResult::from_outcome(
                heur::HeurOutcome::NoCandidate,
            ));
        }

        // Preserve identical Scan charges for every rule while converting the
        // incumbent to `f64` only for diving rules that consume it.
        let inc_f64: Option<Vec<f64>> = input.incumbent.and_then(|vals| {
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(vals.len().max(1)).unwrap_or(u64::MAX),
            );
            matches!(self.rule, heur::RuleFamily::Dive(_)).then(|| {
                vals.iter()
                    .map(|r| verify::rational_to_f64(r).unwrap_or(0.0))
                    .collect()
            })
        });
        let warm_hint = artifacts.lp.warm_basis.map(|b| submip::WarmBasisHint {
            basis: b,
            parent_lowered: artifacts.lp.lowered.map(Arc::as_ref),
        });
        let sub_heur_policy = if self.rule.lns_class() == heur::LnsClass::Lns {
            context::cap_submip_policy(*input.policy, input.budget.sub_ticks())
        } else {
            *input.policy
        };
        let sub_ctx = neighborhood::SubMipContext {
            shared_model: artifacts.lp.shared_model,
            root_prop: artifacts.lp.root_prop,
            structure: Some(st),
            warm_basis: warm_hint,
            local_boxes: artifacts.hints.local_boxes,
            heur_policy: &sub_heur_policy,
            lp_policy: &self.lp_policy,
            active_slot: artifacts.active_slot,
            incumbent_state: artifacts.incumbent_state,
            sub_presolver: ctrl.sub_presolver,
            sub_solver: ctrl.sub_solver,
        };
        let frame_budget = Some(input.budget.as_cap().sub_ticks());
        let out = dispatch::dispatch_rule(
            dispatch::DispatchArgs {
                rule: self.rule,
                lp_policy: &self.lp_policy,
                st,
                pool,
                input: &input,
                artifacts,
                sub_ctx,
                inc_f64: inc_f64.as_deref(),
                ctrl,
                frame_budget,
            },
            frame.clock_mut(),
        )?;

        let _ = frame.finish();

        let outcome = match out.candidate {
            Some(c) => heur::HeurOutcome::Candidate(c),
            None => heur::HeurOutcome::NoCandidate,
        };
        Ok(heur::HeurExecResult {
            outcome,
            skeletons: out.skeletons,
            lock_fixing_partial: out.lock_fixing_partial,
            submip_reach: out.submip_reach,
        })
    }
}

impl heur::PrimalHeuristic for RuleAdapter {
    fn rule(&self) -> Option<heur::RuleFamily> {
        Some(self.rule)
    }

    fn source(&self) -> heur::CandidateSource {
        self.rule.source()
    }

    fn run(
        &mut self,
        input: heur::HeurRunInput<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<heur::HeurOutcome, heur::HeurError> {
        let mut frame = clock.push_frame(input.budget.as_cap());
        let st = structure::Structure::extract_from_model(input.model, frame.clock_mut());
        if frame.is_expired() {
            let _ = frame.finish();
            return Ok(heur::HeurOutcome::NoCandidate);
        }
        let pool = pool::CandidatePool::new(4);
        let outcome = self.run_with_shared(&st, &pool, input, None, frame.clock_mut())?;
        let _ = frame.finish();

        Ok(outcome)
    }

    fn execute(
        &mut self,
        ctx: &mut heur::HeurContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<heur::HeurExecResult, heur::HeurError> {
        self.run_with_basis_outcome(
            ctx.structure,
            ctx.pool,
            ctx.input,
            ctx.artifacts.reborrow(),
            ctx.ctrl,
            clock,
        )
    }
}
