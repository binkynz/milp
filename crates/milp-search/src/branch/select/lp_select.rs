//! LP-assisted strong-branching selection loop with probing, caching, dominance, and learning.

use milp_core::problem::column;
use milp_core::{clock, domain, invariant, util};
use milp_exact::number;
use milp_model::kernel::{pseudocost as kpc, trail as kernel_trail};
use milp_model::lp_bridge::session;
use milp_model::policy;
use milp_simplex::bound;

use super::budget;
use super::probe_eval;
use super::scoring;
use crate::branch::{self, probe, pseudocost, strong_cache, trail};

/// Inputs of one selection call, fixed before any candidate is ranked or probed.
struct SelectEnv<'a> {
    input: branch::BranchInput<'a>,
    lp_ctx: super::LpSelectContext,
    cancel: Option<&'a clock::CancelToken>,
    scoring: policy::BranchScoringPolicy,
    inc_presence: super::IncumbentPresence,
    primal_urgency: f64,
    pseudo_cap: Option<f64>,
}

/// Shape of the eligible candidates left in the ranking scratch.
struct Ranking {
    eligible_len: usize,
    unreliable_count: usize,
    /// Whether the scratch is sorted by score, as probing needs.
    sorted: bool,
    top_unreliable_frac_ppm: u64,
}

/// Progress of the strong-branching round at one node.
struct ProbeRound {
    node_key: strong_cache::NodeKey,
    lp_stamp: strong_cache::LpChangeStamp,
    probe_policy: policy::BranchProbePolicy,
    active_hold: Option<session::LpHold>,
    extra_fixings: Vec<branch::DomainBoundChange>,
    live_improved: bool,
    fails: usize,
    probes_done: usize,
    best_score: Option<f64>,
}

impl ProbeRound {
    /// Updates the lookahead counters from a probe that closed neither arm.
    fn observe(
        &mut self,
        evaluated: &probe_eval::EvaluatedProbe,
        from_cache: bool,
        parent_obj: f64,
    ) {
        if !from_cache
            && (budget::cached_arm_is_productive(&evaluated.down, parent_obj)
                || budget::cached_arm_is_productive(&evaluated.up, parent_obj))
        {
            self.live_improved = true;
        }
        let both_unsolved = matches!(
            evaluated.down,
            strong_cache::CachedArmOutcome::Unsolved { .. }
        ) && matches!(
            evaluated.up,
            strong_cache::CachedArmOutcome::Unsolved { .. }
        );
        if both_unsolved {
            self.fails = self.fails.saturating_add(1);
            return;
        }
        let sc = evaluated.conditioned_score;
        let improved = match self.best_score {
            None => true,
            Some(prev) => {
                if prev == 0.0 {
                    sc > prev + 1e-15
                } else {
                    sc > prev * (1.0 + 1e-6)
                }
            }
        };
        if improved {
            self.best_score = Some(sc);
            self.fails = 0;
        } else {
            self.fails = self.fails.saturating_add(1);
        }
    }
}

/// What the probing loop does after one candidate.
enum ProbeFlow {
    Next,
    Stop,
    Prune(branch::PruneReason),
}

/// Why the probed arms or the lifted node bound close the node, if they do.
fn closing_reason(
    evaluated: &probe_eval::EvaluatedProbe,
    rt: &super::LpSelectRuntime<'_>,
) -> Option<branch::PruneReason> {
    if evaluated.down.is_fathomed() && evaluated.up.is_fathomed() {
        let by_bound = |arm: &strong_cache::CachedArmOutcome| {
            matches!(
                arm,
                strong_cache::CachedArmOutcome::Fathomed {
                    safe_bound: Some(_)
                }
            )
        };
        return Some(if by_bound(&evaluated.down) || by_bound(&evaluated.up) {
            branch::PruneReason::ObjectiveCutoff
        } else {
            branch::PruneReason::Infeasible
        });
    }
    let dominance = rt.dominance?;

    rt.proof_bounds
        .lifted_node_lb
        .as_ref()
        .is_some_and(|lb| dominance.dominates(lb))
        .then_some(branch::PruneReason::ObjectiveCutoff)
}

impl super::ReliabilitySelector {
    pub(crate) fn select_with_lp_with_learning(
        &mut self,
        input: branch::BranchInput<'_>,
        lp_ctx: super::LpSelectContext,
        rt: &mut super::LpSelectRuntime<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<super::LpSelectOutcome, branch::BranchError> {
        if input.candidates.is_empty() {
            return Err(branch::BranchError::EmptyCandidateSet);
        }

        let in_cooldown = self.table.in_cooldown();
        if in_cooldown {
            self.table.step_node();
            self.pending.cooldown_steps = self.pending.cooldown_steps.saturating_add(1);
        }
        let suppress_sb_for_cooldown = in_cooldown && input.depth > 0;
        let env = self.select_env(input, lp_ctx, cancel);
        let ranking = self.rank_candidates(&env, suppress_sb_for_cooldown);

        // Eligibility sweep (priority filter, collect, col sort) touches every input candidate;
        // the reliability pass looks up and scores every eligible candidate, mirroring the
        // per-candidate node charge of `select_branch`.
        clock.record_scan(input.candidates.len());
        clock.record(
            clock::CounterFamily::Node,
            util::sat_u64(ranking.eligible_len),
        );

        let budget = budget::compute_sb_budget_with_context(
            &input,
            budget::SbBudgetContext {
                resolve_pass: lp_ctx.resolve_pass,
                was_in_cooldown: suppress_sb_for_cooldown,
                total_eligible: ranking.eligible_len,
                unreliable_count: ranking.unreliable_count,
                total_integer_cols: self.count_integer_cols(rt.lp, clock),
                zero_gain_streak: self.zero_gain_streak,
                active_workers: self.active_workers,
                top_unreliable_frac_ppm: ranking.top_unreliable_frac_ppm,
            },
        );

        let mut round = self.open_round(&env, rt);
        if budget.allow_sb {
            let probed = self.probe_ranked(&env, &budget, &ranking, &mut round, rt, clock);
            if !matches!(probed, Ok(None)) {
                self.probe_cache.evict_node(round.node_key);
            }
            if let Some(reason) = probed? {
                return Ok(super::LpSelectOutcome::PruneNode { reason });
            }
        }

        if !round.extra_fixings.is_empty() {
            return Ok(super::LpSelectOutcome::TightenedResolve(
                round.extra_fixings,
            ));
        }

        if lp_ctx.lp_hold.is_none()
            && round.probes_done > 0
            && let Some(hold) = round.active_hold
            && let Err(err) = rt.lp.resume(&hold)
        {
            self.probe_cache.evict_node(round.node_key);
            return Err(branch::BranchError::Session(err));
        }

        // Final selection pass: one open-bound check plus a probe lookup or pseudocost score
        // per eligible candidate.
        clock.record(
            clock::CounterFamily::Node,
            util::sat_u64(ranking.eligible_len),
        );
        let Some(winner) = self.pick_winner(&env, &ranking, &round, rt) else {
            return Ok(super::LpSelectOutcome::TightenedResolve(
                round.extra_fixings,
            ));
        };

        Ok(self.branch_on(&env, &winner, round, rt))
    }

    fn select_env<'a>(
        &self,
        input: branch::BranchInput<'a>,
        lp_ctx: super::LpSelectContext,
        cancel: Option<&'a clock::CancelToken>,
    ) -> SelectEnv<'a> {
        let inc_presence =
            if lp_ctx.cutoff.is_some() || self.search_regime.incumbent_state().is_present() {
                super::IncumbentPresence::Present
            } else {
                lp_ctx.incumbent_presence()
            };

        SelectEnv {
            input,
            lp_ctx,
            cancel,
            scoring: probe_eval::regime_adjusted_scoring(
                &input.policy.scoring,
                &self.search_regime,
            ),
            inc_presence,
            primal_urgency: self.search_regime.steering().primal_urgency,
            pseudo_cap: self.pseudo_cutoff_cap(lp_ctx.parent_obj, lp_ctx.cutoff),
        }
    }

    /// Scores every top-priority candidate into the ranking scratch, sorting it only when
    /// strong branching may consume the order.
    fn rank_candidates(&mut self, env: &SelectEnv<'_>, suppress_sb_for_cooldown: bool) -> Ranking {
        let input = &env.input;
        let sb_structurally_blocked = suppress_sb_for_cooldown
            || env.lp_ctx.resolve_pass >= 2
            || input.policy.probe.max_pivots.get() == 0;
        let min_obs = self.effective_reliability_threshold(
            input.metrics,
            input.policy.scoring.reliability_threshold.get(),
        );
        let unprobed_env = probe_eval::UnprobedScoreEnv {
            global_priors: pseudocost::scoring::resolved_global_priors(
                &self.table,
                Some(&self.steering),
            ),
            steering: &self.steering,
            scoring: &env.scoring,
            inc_presence: env.inc_presence,
            primal_urgency: env.primal_urgency,
            pseudo_cap: env.pseudo_cap,
        };
        let top_priority = input.policy.scoring.honor_priority_orders.is_on().then(|| {
            input
                .candidates
                .iter()
                .map(|c| c.priority_class)
                .min()
                .unwrap_or_else(|| milp_core::problem::metadata::PriorityClass::new(0))
        });
        self.scratch.ranked.clear();
        self.scratch.ranked.reserve(input.candidates.len());
        let mut unreliable_count = 0_usize;
        for (cand_idx, c) in input.candidates.iter().enumerate() {
            if let Some(top_p) = top_priority
                && c.priority_class != top_p
            {
                continue;
            }
            let entry = self.table.entry(c.col);
            let st_col = self.steering.column(c.col);
            let reliability = match entry {
                Some(e) if e.is_reliable(min_obs) => super::CandidateReliability::Reliable,
                Some(e) if e.down_obs > 0 && e.up_obs > 0 => {
                    super::CandidateReliability::PartiallyObserved
                }
                _ => super::CandidateReliability::Uninitialized,
            };
            if reliability.is_unreliable() {
                unreliable_count = unreliable_count.saturating_add(1);
            }
            let (score, origin) =
                scoring::score_unprobed_conditioned(c, entry, st_col, unprobed_env);
            self.scratch.ranked.push(super::RankedEntry {
                cand_idx,
                col: c.col,
                score,
                origin,
                reliability,
            });
        }

        let eligible_len = self.scratch.ranked.len();
        let sorted = !sb_structurally_blocked
            && unreliable_count > 0
            && (eligible_len > 1 || (input.depth == 0 && eligible_len == 1));
        let top_unreliable_frac_ppm = if sorted {
            util::sort_by_score_desc(&mut self.scratch.ranked, |c| c.score, |c| c.col);
            let lookahead_window = usize::try_from(input.policy.probe.lookahead_cap.get())
                .unwrap_or(8)
                .saturating_mul(2)
                .clamp(1, eligible_len.max(1));
            probe_eval::compute_top_unreliable_frac_ppm(&self.scratch.ranked, lookahead_window)
        } else {
            0
        };

        Ranking {
            eligible_len,
            unreliable_count,
            sorted,
            top_unreliable_frac_ppm,
        }
    }

    /// Integer columns of the active problem, counted from the LP when no cached total is set.
    fn count_integer_cols(&self, lp: &session::LpSession, clock: &mut clock::DetClock) -> usize {
        if let Some(count) = self.total_integer_cols {
            return count;
        }
        let integrality = &lp.lowered().col_integrality;
        clock.record_scan(integrality.len());

        integrality
            .iter()
            .filter(|&&k| k == column::Integrality::Integer)
            .count()
    }

    /// Starts the node's probing state and drops cached probes of earlier generations.
    fn open_round(&mut self, env: &SelectEnv<'_>, rt: &super::LpSelectRuntime<'_>) -> ProbeRound {
        let (input, lp_ctx) = (&env.input, &env.lp_ctx);
        let node_gen = if let Some(lc) = rt.learn_ctx.as_ref() {
            lc.spec.1.tree.generation
        } else {
            self.resolve_fallback_generation(input.node_id, input.depth, lp_ctx.resolve_pass)
        };
        self.probe_cache.evict_generations_before(node_gen);
        self.scratch.probed.clear();

        ProbeRound {
            node_key: strong_cache::NodeKey::new(node_gen, input.node_id),
            lp_stamp: strong_cache::LpChangeStamp::new(
                rt.lp.dynamic_cut_count(),
                rt.trail.kernel().len(),
                lp_ctx.cutoff,
                lp_ctx.resolve_pass,
            ),
            probe_policy: budget::adaptive_probe_policy(
                input.policy.probe,
                input.depth,
                self.zero_gain_streak,
            ),
            active_hold: lp_ctx.lp_hold,
            extra_fixings: Vec::new(),
            live_improved: false,
            fails: 0,
            probes_done: 0,
            best_score: None,
        }
    }

    /// Probes unreliable candidates in rank order within `budget`, returning the prune reason
    /// when the node closes. The caller evicts the node's cache on a prune or an error.
    fn probe_ranked(
        &mut self,
        env: &SelectEnv<'_>,
        budget: &budget::SbBudget,
        ranking: &Ranking,
        round: &mut ProbeRound,
        rt: &mut super::LpSelectRuntime<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<branch::PruneReason>, branch::BranchError> {
        let hard_cap = budget.work_cap.saturating_mul(super::SB_HARD_WORK_MULT);
        let mut sb_frame = clock.push_frame_sub_ticks(hard_cap);
        let ranked_len = if ranking.unreliable_count > 0 {
            self.scratch.ranked.len()
        } else {
            0
        };
        for r_idx in 0..ranked_len {
            let Some(ranked_entry) = self.scratch.ranked.get(r_idx).copied() else {
                break;
            };
            if !ranked_entry.reliability.is_unreliable() {
                continue;
            }
            let Some(cand) = env.input.candidates.get(ranked_entry.cand_idx) else {
                continue;
            };
            if clock::CancelToken::any_cancelled(env.cancel) {
                return Err(branch::BranchError::Stopped {
                    reason: clock::StopReason::Cancelled,
                });
            }
            let Some(cur_b) = rt.trail.bounds(cand.col) else {
                continue;
            };
            if cur_b.is_fixed() {
                continue;
            }
            let elapsed = sb_frame.elapsed_sub_ticks();
            if sb_frame.is_expired() && elapsed < hard_cap {
                return Err(branch::BranchError::Stopped {
                    reason: clock::StopReason::WorkLimit,
                });
            }
            if elapsed >= budget.work_cap
                || sb_frame.is_expired()
                || round.probes_done >= budget.max_probes
                || round.fails >= budget.eff_lookahead
            {
                break;
            }
            match self.probe_ranked_candidate(env, cand, cur_b, round, rt, sb_frame.clock_mut())? {
                ProbeFlow::Next => {}
                ProbeFlow::Stop => break,
                ProbeFlow::Prune(reason) => return Ok(Some(reason)),
            }
        }
        if sb_frame.is_expired() && sb_frame.elapsed_sub_ticks() < hard_cap {
            return Err(branch::BranchError::Stopped {
                reason: clock::StopReason::WorkLimit,
            });
        }
        let _ = sb_frame.finish();

        // Cache-only re-entries (`probes_done == 0` and no forced fixing) solved no LP probe
        // and must not emit phantom ZeroGain cooldown rounds.
        if round.probes_done > 0 || !round.extra_fixings.is_empty() {
            let any_productive = round.live_improved || !round.extra_fixings.is_empty();
            let outcome = if any_productive {
                branch::SbRoundOutcome::ImprovedBoundOrCutoff
            } else {
                branch::SbRoundOutcome::ZeroGain
            };
            self.note_sb_round(outcome, env.input.policy.sb_backoff);
        }

        Ok(None)
    }

    /// Evaluates one open candidate and applies whatever its arms prove about the node.
    fn probe_ranked_candidate(
        &mut self,
        env: &SelectEnv<'_>,
        cand: &branch::BranchCandidate,
        cur_b: domain::Bounds,
        round: &mut ProbeRound,
        rt: &mut super::LpSelectRuntime<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<ProbeFlow, branch::BranchError> {
        let split = kpc::split_bounds_around_lp(cand.lp_value, cur_b.lower(), cur_b.upper());
        clock.record(clock::CounterFamily::Scan, 1);
        let cached = self.cached_probe(env, cand, split, round);
        let from_cache = cached.is_some();
        let mut evaluated = match cached {
            Some(hit) => hit,
            None => self.live_probe(env, cand, round, rt, clock)?,
        };

        probe_eval::apply_arm_dominance_and_lift(
            &mut evaluated,
            &env.lp_ctx,
            rt.dominance,
            &mut rt.proof_bounds,
        );
        if let Some(reason) = closing_reason(&evaluated, rt) {
            self.record_sb_closure(cand.col, env.input.policy.sb_backoff);
            return Ok(ProbeFlow::Prune(reason));
        }
        if let Some(fixing) = evaluated.single_forced_fixing() {
            let flow = self.apply_forced_fixing(env, cand.col, fixing, round, rt)?;
            if matches!(flow, ProbeFlow::Stop) {
                self.scratch.probed.push(evaluated);
            }
            return Ok(flow);
        }

        round.observe(&evaluated, from_cache, env.lp_ctx.parent_obj);
        self.scratch.probed.push(evaluated);

        Ok(ProbeFlow::Next)
    }

    /// Re-scores a probe cached for this node under the same split and LP state.
    fn cached_probe(
        &mut self,
        env: &SelectEnv<'_>,
        cand: &branch::BranchCandidate,
        (floor_val, ceil_val): (i64, i64),
        round: &ProbeRound,
    ) -> Option<probe_eval::EvaluatedProbe> {
        let hit = self
            .probe_cache
            .lookup(strong_cache::CacheLookupRequest::new(
                round.node_key,
                cand.col,
                floor_val,
                ceil_val,
                env.lp_ctx.parent_obj,
                round.lp_stamp,
            ))?;

        Some(probe_eval::evaluate_probe_arms(
            cand,
            (hit.floor_val, hit.ceil_val),
            (&hit.down, &hit.up),
            (Some(hit.down_gain), Some(hit.up_gain)),
            (&self.table, &self.steering),
            env.eval_context(),
        ))
    }

    /// Solves both arms of `cand`, then caches and records what they show.
    fn live_probe(
        &mut self,
        env: &SelectEnv<'_>,
        cand: &branch::BranchCandidate,
        round: &mut ProbeRound,
        rt: &mut super::LpSelectRuntime<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<probe_eval::EvaluatedProbe, branch::BranchError> {
        let parent_obj = env.lp_ctx.parent_obj;
        let hold = *round.active_hold.get_or_insert_with(|| rt.lp.hold());
        let probe_out = probe::probe_candidate_with_learning(
            rt.lp,
            rt.trail,
            probe::ProbeRequest {
                candidate: cand,
                parent_obj,
                cutoff: env.lp_ctx.cutoff,
                probe_policy: &round.probe_policy,
                scoring_policy: &env.input.policy.scoring,
                cancel: env.cancel,
                arm_work_cap_sub_ticks: None,
                lp_hold: Some(hold),
            },
            rt.learn_ctx.as_mut(),
            Some((&self.table, &self.steering)),
            clock,
        )?;
        round.probes_done = round.probes_done.saturating_add(1);
        let cache_entry =
            strong_cache::CachedProbeEntry::from_outcome(&probe_out, parent_obj, round.lp_stamp);
        self.probe_cache
            .insert(round.node_key, cand.col, cache_entry);
        self.record_probe_observations(cand, parent_obj, &probe_out);
        let down = strong_cache::CachedArmOutcome::from_probe_arm(&probe_out.down);
        let up = strong_cache::CachedArmOutcome::from_probe_arm(&probe_out.up);

        Ok(probe_eval::evaluate_probe_arms(
            cand,
            (probe_out.floor_val, probe_out.ceil_val),
            (&down, &up),
            (None, None),
            (&self.table, &self.steering),
            env.eval_context(),
        ))
    }

    /// Tightens the trail and LP to the only open arm: prunes on a conflict, and otherwise stops
    /// the round so the relaxation is solved again under the fixing.
    fn apply_forced_fixing(
        &mut self,
        env: &SelectEnv<'_>,
        col: column::Id,
        (forced_side, forced_val): (domain::Side, i64),
        round: &mut ProbeRound,
        rt: &mut super::LpSelectRuntime<'_>,
    ) -> Result<ProbeFlow, branch::BranchError> {
        round.live_improved = true;
        self.steering.record_closure(col);
        self.steering_delta.closures.push(col);
        self.record_inference_bump(col, 1.0);
        let outcome = rt
            .trail
            .tighten(
                col,
                forced_side,
                forced_val,
                kernel_trail::TrailReason::Decision,
                trail::BoxOrigin::Exact,
                false,
            )
            .map_err(|_| branch::BranchError::InvalidDomainBound {
                col,
                lower: forced_val,
                upper: forced_val,
            })?;
        let conflict_or_cross = outcome == kernel_trail::TightenOutcome::Conflict
            || rt
                .lp
                .column_bounds(col)
                .is_some_and(|lp_b| match forced_side {
                    domain::Side::Lower => forced_val > lp_b.upper(),
                    domain::Side::Upper => forced_val < lp_b.lower(),
                });
        if conflict_or_cross {
            self.note_sb_round(
                branch::SbRoundOutcome::ImprovedBoundOrCutoff,
                env.input.policy.sb_backoff,
            );
            return Ok(ProbeFlow::Prune(branch::PruneReason::Infeasible));
        }
        if let Some(hold) = round.active_hold {
            rt.lp.resume(&hold).map_err(branch::BranchError::Session)?;
        }
        match rt
            .lp
            .tighten_column(col, forced_side, forced_val)
            .map_err(branch::BranchError::Session)?
        {
            bound::Tightened::Applied | bound::Tightened::Unchanged => {}
            bound::Tightened::Empty => {
                return Err(branch::BranchError::Invariant(invariant::Error::new(
                    &"branch::select::lp_select::lp_box_desync",
                )));
            }
        }
        round
            .extra_fixings
            .push(branch::DomainBoundChange::new(col, forced_side, forced_val));

        Ok(ProbeFlow::Stop)
    }

    fn pick_winner<'a>(
        &mut self,
        env: &SelectEnv<'a>,
        ranking: &Ranking,
        round: &ProbeRound,
        rt: &super::LpSelectRuntime<'_>,
    ) -> Option<probe_eval::SelectedCandidate<'a>> {
        let candidates = env.input.candidates;
        let sel_env = probe_eval::CandidateSelectionEnv {
            table: &self.table,
            steering: &self.steering,
            scoring: &env.scoring,
            inc_presence: env.inc_presence,
            primal_urgency: env.primal_urgency,
            pseudo_cap: env.pseudo_cap,
            lock_table: rt
                .learn_ctx
                .as_ref()
                .map(|lc| &lc.spec.0.problems.structure.locks),
        };
        let scratch = &mut self.scratch;
        if round.probes_done > 0 {
            probe_eval::fill_eligible_indices(&env.input, &mut scratch.eligible);
            return scoring::select_near_best_eligible_with_scratch(
                &scratch.eligible,
                candidates,
                &scratch.probed,
                rt.trail,
                sel_env,
                &mut scratch.probe_order,
                &mut scratch.eval_buf,
            );
        }
        if !ranking.sorted && scratch.probed.is_empty() {
            return scoring::select_near_best_from_unsorted_entries(
                &scratch.ranked,
                candidates,
                rt.trail,
                sel_env,
            );
        }

        scoring::select_near_best_from_ranked_entries(
            &scratch.ranked,
            candidates,
            &scratch.probed,
            rt.trail,
            sel_env,
            &mut scratch.probe_order,
            &mut scratch.eval_buf,
        )
    }

    /// Builds the two-child step on `winner`, carrying any dual bounds its probe proved.
    fn branch_on(
        &mut self,
        env: &SelectEnv<'_>,
        winner: &probe_eval::SelectedCandidate<'_>,
        round: ProbeRound,
        rt: &mut super::LpSelectRuntime<'_>,
    ) -> super::LpSelectOutcome {
        let score_ppm = pseudocost::scoring::float_to_clamped_ppm(winner.raw_score);
        let cur_bounds = rt
            .trail
            .bounds(winner.cand.col)
            .unwrap_or(winner.cand.current_bounds);
        let (floor_val, ceil_val) = kpc::split_bounds_around_lp(
            winner.cand.lp_value,
            cur_bounds.lower(),
            cur_bounds.upper(),
        );

        let (objective, obj_offset) = (env.lp_ctx.objective.as_ref(), env.lp_ctx.obj_offset);
        let (down_opt, up_opt) =
            if let Some(ep) = winner.probe_idx.and_then(|i| self.scratch.probed.get(i)) {
                (
                    ep.down.model_bound_opt(objective, obj_offset),
                    ep.up.model_bound_opt(objective, obj_offset),
                )
            } else {
                self.probe_cache
                    .peek_child_bounds_opt(
                        round.node_key,
                        winner.cand.col,
                        floor_val,
                        ceil_val,
                        objective,
                        obj_offset,
                    )
                    .unwrap_or((None, None))
            };
        rt.proof_bounds.down_proved_lb = down_opt.clone();
        rt.proof_bounds.up_proved_lb = up_opt.clone();
        let (down_est, up_est) = (
            down_opt.unwrap_or_else(number::Rational::zero),
            up_opt.unwrap_or_else(number::Rational::zero),
        );

        self.probe_cache.evict_node(round.node_key);
        let step = probe_eval::build_branch_step(
            winner.cand,
            score_ppm,
            winner.origin,
            (floor_val, ceil_val),
            (down_est, up_est),
            round.extra_fixings,
        );

        super::LpSelectOutcome::Branch(Box::new(step))
    }
}

impl SelectEnv<'_> {
    const fn eval_context(&self) -> probe_eval::ProbeEvalContext<'_> {
        probe_eval::ProbeEvalContext {
            parent_obj: self.lp_ctx.parent_obj,
            pseudo_cap: self.pseudo_cap,
            inc_presence: self.inc_presence,
            primal_urgency: self.primal_urgency,
            scoring: &self.scoring,
        }
    }
}
