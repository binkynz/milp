mod budget_ramp;
mod priority_basic;
mod probing_cache;
mod scoring_dominance;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, metadata};
use milp_exact::number;

use super::budget;
use super::probe_eval;
use super::scoring;
use crate::branch::{self, probe, pseudocost, select, state, strong_cache};

impl select::ReliabilitySelector {
    fn select_branch(
        &mut self,
        input: branch::BranchInput<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Box<branch::BranchStep>, branch::BranchError> {
        if input.candidates.is_empty() {
            return Err(branch::BranchError::EmptyCandidateSet);
        }
        clock.record(
            clock::CounterFamily::Node,
            u64::try_from(input.candidates.len()).unwrap_or(u64::MAX),
        );

        let eligible = super::probe_eval::collect_eligible_candidates(&input);
        let eff_scoring =
            super::probe_eval::regime_adjusted_scoring(&input.policy.scoring, &self.search_regime);
        let inc_presence = if self.search_regime.incumbent_state().is_present() {
            super::IncumbentPresence::Present
        } else {
            super::IncumbentPresence::Absent
        };
        let Some(winner) = scoring::select_near_best_candidate(
            &eligible,
            &[],
            probe_eval::CandidateSelectionEnv {
                table: &self.table,
                steering: &self.steering,
                scoring: &eff_scoring,
                inc_presence,
                primal_urgency: self.search_regime.steering().primal_urgency,
                pseudo_cap: None,
                lock_table: None,
            },
        ) else {
            return Err(branch::BranchError::EmptyCandidateSet);
        };
        let score_ppm = pseudocost::scoring::float_to_clamped_ppm(winner.raw_score);

        let bounds = milp_model::kernel::pseudocost::split_bounds_around_lp(
            winner.cand.lp_value,
            winner.cand.current_bounds.lower(),
            winner.cand.current_bounds.upper(),
        );
        let step = super::probe_eval::build_branch_step(
            winner.cand,
            score_ppm,
            winner.origin,
            bounds,
            (number::Rational::zero(), number::Rational::zero()),
            Vec::new(),
        );

        Ok(Box::new(step))
    }

    fn select_with_lp(
        &mut self,
        input: branch::BranchInput<'_>,
        lp_ctx: select::LpSelectContext,
        lp: &mut milp_model::lp_bridge::session::LpSession,
        trail: &mut crate::branch::trail::BranchTrail,
        cancel: Option<&milp_core::clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<select::LpSelectOutcome, branch::BranchError> {
        let mut rt = super::LpSelectRuntime {
            lp,
            trail,
            learn_ctx: None,
            dominance: None,
            proof_bounds: super::StrongBranchProofBounds::default(),
        };

        self.select_with_lp_with_learning(input, lp_ctx, &mut rt, cancel, clock)
    }
}

fn probe_arm_estimate(
    arm: &probe::ProbeArmOutcome,
    objective: Option<&state::ObjectiveState>,
    obj_offset: i128,
) -> number::Rational {
    strong_cache::CachedArmOutcome::from_probe_arm(arm)
        .model_bound_opt(objective, obj_offset)
        .unwrap_or_else(number::Rational::zero)
}

fn compute_sb_budget(
    input: &branch::BranchInput<'_>,
    resolve_pass: usize,
    was_in_cooldown: bool,
    total_eligible: usize,
    unreliable_count: usize,
) -> budget::SbBudget {
    compute_sb_budget_with_streak(
        input,
        resolve_pass,
        was_in_cooldown,
        total_eligible,
        unreliable_count,
        0,
    )
}

fn compute_sb_budget_with_streak(
    input: &branch::BranchInput<'_>,
    resolve_pass: usize,
    was_in_cooldown: bool,
    total_eligible: usize,
    unreliable_count: usize,
    zero_gain_streak: u32,
) -> budget::SbBudget {
    let top_unreliable_frac_ppm = if unreliable_count == 0 {
        0
    } else {
        (u64::try_from(unreliable_count)
            .unwrap_or(1)
            .saturating_mul(super::PPM_SCALE)
            / u64::try_from(total_eligible.max(1)).unwrap_or(1))
        .min(super::PPM_SCALE)
    };
    budget::compute_sb_budget_with_context(
        input,
        budget::SbBudgetContext {
            resolve_pass,
            was_in_cooldown,
            total_eligible,
            unreliable_count,
            total_integer_cols: total_eligible,
            zero_gain_streak,
            active_workers: 1,
            top_unreliable_frac_ppm,
        },
    )
}

fn arm_is_productive(arm: &probe::ProbeArmOutcome, parent_obj: f64) -> bool {
    budget::cached_arm_is_productive(
        &strong_cache::CachedArmOutcome::from_probe_arm(arm),
        parent_obj,
    )
}

fn make_test_cand(
    col: column::Id,
    lp_value: f64,
    conflict_score_ppm: u64,
    inference_gain_ppm: u64,
) -> branch::BranchCandidate {
    branch::BranchCandidate {
        col,
        lp_value,
        current_bounds: domain::Bounds::new(0, 1).unwrap(),
        conflict_score_ppm,
        inference_gain_ppm,
        priority_class: metadata::PriorityClass::new(0),
    }
}
