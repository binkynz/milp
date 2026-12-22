mod budget_ramp;
mod priority_basic;
mod probing_cache;
mod scoring_dominance;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, metadata};
use milp_core::util;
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
            util::sat_u64(input.candidates.len()),
        );

        let eligible = collect_eligible_candidates(&input);
        let eff_scoring =
            super::probe_eval::regime_adjusted_scoring(&input.policy.scoring, &self.search_regime);
        let inc_presence = if self.search_regime.incumbent_state().is_present() {
            super::IncumbentPresence::Present
        } else {
            super::IncumbentPresence::Absent
        };
        let Some(winner) = select_near_best_candidate(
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

struct RankedCandidate<'a> {
    cand: &'a branch::BranchCandidate,
    score: f64,
    origin: branch::BranchScoreOrigin,
    reliability: select::CandidateReliability,
}

fn collect_eligible_candidates<'a>(
    input: &'a branch::BranchInput<'a>,
) -> Vec<&'a branch::BranchCandidate> {
    let mut indices = Vec::new();
    probe_eval::fill_eligible_indices(input, &mut indices);
    indices
        .into_iter()
        .filter_map(|idx| input.candidates.get(idx))
        .collect()
}

fn select_near_best_from_ranked<'a>(
    ranked_all: &[RankedCandidate<'a>],
    probed_scores: &[probe_eval::EvaluatedProbe],
    trail: &crate::branch::trail::BranchTrail,
    env: probe_eval::CandidateSelectionEnv<'_>,
) -> Option<probe_eval::SelectedCandidate<'a>> {
    if ranked_all.is_empty() {
        return None;
    }
    let cands: Vec<branch::BranchCandidate> =
        ranked_all.iter().map(|r| (*r.cand).clone()).collect();
    let entries: Vec<select::RankedEntry> = ranked_all
        .iter()
        .enumerate()
        .map(|(cand_idx, r)| select::RankedEntry {
            cand_idx,
            col: r.cand.col,
            score: r.score,
            origin: r.origin,
            reliability: r.reliability,
        })
        .collect();
    let mut probe_order = Vec::new();
    let mut eval_buf = Vec::new();
    let selected = scoring::select_near_best_from_ranked_entries(
        &entries,
        &cands,
        probed_scores,
        trail,
        env,
        &mut probe_order,
        &mut eval_buf,
    )?;
    let orig_idx = ranked_all
        .iter()
        .position(|r| r.cand.col == selected.cand.col)?;
    let orig_cand = ranked_all.get(orig_idx)?.cand;
    Some(probe_eval::SelectedCandidate {
        cand: orig_cand,
        raw_score: selected.raw_score,
        tie_score: selected.tie_score,
        origin: selected.origin,
        probe_idx: selected.probe_idx,
    })
}

fn select_near_best_candidate<'a>(
    candidates: &[&'a branch::BranchCandidate],
    probed_scores: &[probe_eval::EvaluatedProbe],
    env: probe_eval::CandidateSelectionEnv<'_>,
) -> Option<probe_eval::SelectedCandidate<'a>> {
    if candidates.is_empty() {
        return None;
    }
    let global_priors = pseudocost::scoring::resolved_global_priors(env.table, Some(env.steering));
    let mut probe_order = Vec::new();
    budget::FirstIndexCursor::fill_order(probed_scores.iter().map(|ep| ep.col), &mut probe_order);
    let mut probe_cursor = budget::FirstIndexCursor::from_sorted(&probe_order);
    let compute_lock = env.lock_table.is_some()
        && !matches!(
            env.scoring.mode,
            milp_model::policy::HybridBranchMode::Pseudocost
        );
    let mut max_lock = 0_u64;
    if compute_lock {
        for &c in candidates {
            max_lock = max_lock.max(scoring::lock_impact_raw(c.col, env.lock_table));
        }
    }

    let mut evaluated: Vec<probe_eval::SelectedCandidate<'a>> =
        Vec::with_capacity(candidates.len());
    for &c in candidates {
        let probe_idx = probe_cursor.seek(c.col);
        let st_col = env.steering.column(c.col);
        let (raw_score, origin) = if let Some(ep) = probe_idx.and_then(|i| probed_scores.get(i)) {
            (
                ep.conditioned_score,
                branch::BranchScoreOrigin::StrongBranchProbe,
            )
        } else {
            scoring::score_unprobed_conditioned(
                c,
                env.table.entry(c.col),
                st_col,
                probe_eval::UnprobedScoreEnv {
                    global_priors,
                    steering: env.steering,
                    scoring: env.scoring,
                    inc_presence: env.inc_presence,
                    primal_urgency: env.primal_urgency,
                    pseudo_cap: env.pseudo_cap,
                },
            )
        };
        let tie_score = scoring::compute_near_best_tie_score(c, st_col, &env, max_lock);
        evaluated.push(probe_eval::SelectedCandidate {
            cand: c,
            raw_score,
            tie_score,
            origin,
            probe_idx,
        });
    }
    let best_raw = evaluated
        .iter()
        .map(|s| s.raw_score)
        .max_by(f64::total_cmp)?;
    let band_threshold = scoring::near_best_band_threshold(best_raw, env.scoring.mode);
    let mut best: Option<probe_eval::SelectedCandidate<'a>> = None;
    for cand in evaluated {
        if cand.raw_score.total_cmp(&band_threshold) != std::cmp::Ordering::Less
            && best
                .as_ref()
                .is_none_or(|cur| scoring::is_preferred_candidate(&cand, cur))
        {
            best = Some(cand);
        }
    }
    best
}
