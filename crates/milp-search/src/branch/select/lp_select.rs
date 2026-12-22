//! LP-assisted strong-branching selection loop with probing, caching, dominance, and learning.

use milp_core::problem::column;
use milp_core::{clock, domain, invariant};
use milp_exact::number;
use milp_model::kernel::pseudocost as kpc;
use milp_simplex::bound;

use super::budget;
use super::probe_eval;
use super::scoring;
use crate::branch::{self, probe, pseudocost, strong_cache, trail};

impl super::ReliabilitySelector {
    pub(crate) fn select_with_lp_with_learning(
        &mut self,
        input: branch::BranchInput<'_>,
        lp_ctx: super::LpSelectContext,
        rt: &mut super::LpSelectRuntime<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<super::LpSelectOutcome, branch::BranchError> {
        let lp = &mut *rt.lp;
        let trail = &mut *rt.trail;
        if input.candidates.is_empty() {
            return Err(branch::BranchError::EmptyCandidateSet);
        }

        let in_cooldown = self.table.in_cooldown();
        if in_cooldown {
            self.table.step_node();
            self.pending.cooldown_steps = self.pending.cooldown_steps.saturating_add(1);
        }
        let suppress_sb_for_cooldown = in_cooldown && input.depth > 0;
        let sb_structurally_blocked = suppress_sb_for_cooldown
            || lp_ctx.resolve_pass >= 2
            || input.policy.probe.max_pivots.get() == 0;
        let min_obs = self.effective_reliability_threshold(
            input.metrics,
            input.policy.scoring.reliability_threshold.get(),
        );
        let inc_presence =
            if lp_ctx.cutoff.is_some() || self.search_regime.incumbent_state().is_present() {
                super::IncumbentPresence::Present
            } else {
                lp_ctx.incumbent_presence()
            };
        let eff_scoring =
            probe_eval::regime_adjusted_scoring(&input.policy.scoring, &self.search_regime);
        let primal_urgency = self.search_regime.steering().primal_urgency;
        let pseudo_cap = self.pseudo_cutoff_cap(lp_ctx.parent_obj, lp_ctx.cutoff);

        let global_priors =
            pseudocost::scoring::resolved_global_priors(&self.table, Some(&self.steering));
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
            let (s, origin) = scoring::score_unprobed_conditioned(
                c,
                entry,
                st_col,
                probe_eval::UnprobedScoreEnv {
                    global_priors,
                    steering: &self.steering,
                    scoring: &eff_scoring,
                    inc_presence,
                    primal_urgency,
                    pseudo_cap,
                },
            );
            self.scratch.ranked.push(super::RankedEntry {
                cand_idx,
                col: c.col,
                score: s,
                origin,
                reliability,
            });
        }
        let eligible_len = self.scratch.ranked.len();
        let need_rank_sort = !sb_structurally_blocked
            && unreliable_count > 0
            && (eligible_len > 1 || (input.depth == 0 && eligible_len == 1));
        if need_rank_sort {
            self.scratch
                .ranked
                .sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.col.cmp(&b.col)));
        }
        let top_unreliable_frac_ppm = if need_rank_sort {
            let lookahead_window = usize::try_from(input.policy.probe.lookahead_cap.get())
                .unwrap_or(8)
                .saturating_mul(2)
                .clamp(1, eligible_len.max(1));
            probe_eval::compute_top_unreliable_frac_ppm(&self.scratch.ranked, lookahead_window)
        } else {
            0
        };

        // Eligibility sweep (priority filter, collect, col sort) touches every input candidate;
        // the reliability pass looks up and scores every eligible candidate, mirroring the
        // per-candidate node charge of `select_branch`.
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(input.candidates.len()).unwrap_or(u64::MAX),
        );
        clock.record(
            clock::CounterFamily::Node,
            u64::try_from(eligible_len).unwrap_or(u64::MAX),
        );

        let total_integer_cols = match self.total_integer_cols {
            Some(count) => count,
            None => {
                let integrality = &lp.lowered().col_integrality;
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(integrality.len()).unwrap_or(u64::MAX),
                );
                integrality
                    .iter()
                    .filter(|&&k| k == column::Integrality::Integer)
                    .count()
            }
        };
        let budget = budget::compute_sb_budget_with_context(
            &input,
            budget::SbBudgetContext {
                resolve_pass: lp_ctx.resolve_pass,
                was_in_cooldown: suppress_sb_for_cooldown,
                total_eligible: eligible_len,
                unreliable_count,
                total_integer_cols,
                zero_gain_streak: self.zero_gain_streak,
                active_workers: self.active_workers,
                top_unreliable_frac_ppm,
            },
        );

        let node_gen = if let Some(lc) = rt.learn_ctx.as_ref() {
            lc.spec.1.tree.generation
        } else {
            self.resolve_fallback_generation(input.node_id, input.depth, lp_ctx.resolve_pass)
        };
        self.probe_cache.evict_generations_before(node_gen);
        let node_key = strong_cache::NodeKey::new(node_gen, input.node_id);
        let lp_stamp = strong_cache::LpChangeStamp::new(
            lp.dynamic_cut_count(),
            trail.kernel().len(),
            lp_ctx.cutoff,
            lp_ctx.resolve_pass,
        );

        let mut extra_fixings: Vec<branch::DomainBoundChange> = Vec::new();
        self.scratch.probed.clear();
        let mut live_sb_improved = false;
        let mut fails = 0_usize;
        let mut probes_done = 0_usize;
        let mut best_probe_score: Option<f64> = None;

        let mut active_hold = lp_ctx.lp_hold;
        let effective_probe_policy =
            budget::adaptive_probe_policy(input.policy.probe, input.depth, self.zero_gain_streak);

        if budget.allow_sb {
            let hard_cap = budget.work_cap.saturating_mul(super::SB_HARD_WORK_MULT);
            let mut sb_frame = clock.push_frame_sub_ticks(hard_cap);
            if unreliable_count > 0 {
                for r_idx in 0..self.scratch.ranked.len() {
                    let Some(ranked_entry) = self.scratch.ranked.get(r_idx).copied() else {
                        break;
                    };
                    if !ranked_entry.reliability.is_unreliable() {
                        continue;
                    }
                    let Some(cand) = input.candidates.get(ranked_entry.cand_idx) else {
                        continue;
                    };
                    if clock::CancelToken::any_cancelled(cancel) {
                        self.probe_cache.evict_node(node_key);
                        return Err(branch::BranchError::Stopped {
                            reason: clock::StopReason::Cancelled,
                        });
                    }
                    let Some(cur_b) = trail.bounds(cand.col) else {
                        continue;
                    };
                    if cur_b.is_fixed() {
                        continue;
                    }
                    let elapsed = sb_frame.elapsed_sub_ticks();
                    if sb_frame.is_expired() && elapsed < hard_cap {
                        self.probe_cache.evict_node(node_key);
                        return Err(branch::BranchError::Stopped {
                            reason: clock::StopReason::WorkLimit,
                        });
                    }
                    if elapsed >= budget.work_cap
                        || sb_frame.is_expired()
                        || probes_done >= budget.max_probes
                        || fails >= budget.eff_lookahead
                    {
                        break;
                    }

                    let (floor_val, ceil_val) =
                        kpc::split_bounds_around_lp(cand.lp_value, cur_b.lower(), cur_b.upper());
                    sb_frame.clock_mut().record(clock::CounterFamily::Scan, 1);
                    let eval_ctx = probe_eval::ProbeEvalContext {
                        parent_obj: lp_ctx.parent_obj,
                        pseudo_cap,
                        inc_presence,
                        primal_urgency,
                        scoring: &eff_scoring,
                    };
                    let (mut evaluated, from_cache) = if let Some(hit) =
                        self.probe_cache
                            .lookup(strong_cache::CacheLookupRequest::new(
                                node_key,
                                cand.col,
                                floor_val,
                                ceil_val,
                                lp_ctx.parent_obj,
                                lp_stamp,
                            )) {
                        (
                            probe_eval::evaluate_probe_arms(
                                cand,
                                (hit.floor_val, hit.ceil_val),
                                (&hit.down, &hit.up),
                                (Some(hit.down_gain), Some(hit.up_gain)),
                                (&self.table, &self.steering),
                                eval_ctx,
                            ),
                            true,
                        )
                    } else {
                        let hold = *active_hold.get_or_insert_with(|| lp.hold());
                        let probe_out = match probe::probe_candidate_with_learning(
                            lp,
                            trail,
                            probe::ProbeRequest {
                                candidate: cand,
                                parent_obj: lp_ctx.parent_obj,
                                cutoff: lp_ctx.cutoff,
                                probe_policy: &effective_probe_policy,
                                scoring_policy: &input.policy.scoring,
                                cancel,
                                arm_work_cap_sub_ticks: None,
                                lp_hold: Some(hold),
                            },
                            rt.learn_ctx.as_mut(),
                            Some((&self.table, &self.steering)),
                            sb_frame.clock_mut(),
                        ) {
                            Ok(out) => out,
                            Err(err) => {
                                self.probe_cache.evict_node(node_key);
                                return Err(err);
                            }
                        };
                        probes_done = probes_done.saturating_add(1);
                        let cache_entry = strong_cache::CachedProbeEntry::from_outcome(
                            &probe_out,
                            lp_ctx.parent_obj,
                            lp_stamp,
                        );
                        self.probe_cache.insert(node_key, cand.col, cache_entry);
                        self.record_probe_observations(cand, lp_ctx.parent_obj, &probe_out);
                        let down = strong_cache::CachedArmOutcome::from_probe_arm(&probe_out.down);
                        let up = strong_cache::CachedArmOutcome::from_probe_arm(&probe_out.up);
                        (
                            probe_eval::evaluate_probe_arms(
                                cand,
                                (probe_out.floor_val, probe_out.ceil_val),
                                (&down, &up),
                                (None, None),
                                (&self.table, &self.steering),
                                eval_ctx,
                            ),
                            false,
                        )
                    };

                    probe_eval::apply_arm_dominance_and_lift(
                        &mut evaluated,
                        &lp_ctx,
                        rt.dominance,
                        &mut rt.proof_bounds,
                    );

                    if evaluated.down.is_fathomed() && evaluated.up.is_fathomed() {
                        let reason = if matches!(
                            evaluated.down,
                            strong_cache::CachedArmOutcome::Fathomed {
                                safe_bound: Some(_)
                            }
                        ) || matches!(
                            evaluated.up,
                            strong_cache::CachedArmOutcome::Fathomed {
                                safe_bound: Some(_)
                            }
                        ) {
                            branch::PruneReason::ObjectiveCutoff
                        } else {
                            branch::PruneReason::Infeasible
                        };
                        self.record_sb_closure(cand.col, input.policy.sb_backoff);
                        self.probe_cache.evict_node(node_key);
                        return Ok(super::LpSelectOutcome::PruneNode { reason });
                    }

                    if let Some(dom) = rt.dominance
                        && rt
                            .proof_bounds
                            .lifted_node_lb
                            .as_ref()
                            .is_some_and(|lb| dom.dominates(lb))
                    {
                        self.record_sb_closure(cand.col, input.policy.sb_backoff);
                        self.probe_cache.evict_node(node_key);
                        return Ok(super::LpSelectOutcome::PruneNode {
                            reason: branch::PruneReason::ObjectiveCutoff,
                        });
                    }

                    if let Some((forced_side, forced_val)) = evaluated.single_forced_fixing() {
                        live_sb_improved = true;
                        self.steering.record_closure(cand.col);
                        self.steering_delta.closures.push(cand.col);
                        self.record_inference_bump(cand.col, 1.0);
                        let res = trail.tighten(
                            cand.col,
                            forced_side,
                            forced_val,
                            milp_model::kernel::trail::TrailReason::Decision,
                            trail::BoxOrigin::Exact,
                            false,
                        );
                        let outcome = match res {
                            Ok(out) => out,
                            Err(_) => {
                                self.probe_cache.evict_node(node_key);
                                return Err(branch::BranchError::InvalidDomainBound {
                                    col: cand.col,
                                    lower: forced_val,
                                    upper: forced_val,
                                });
                            }
                        };
                        let conflict_or_cross = outcome
                            == milp_model::kernel::trail::TightenOutcome::Conflict
                            || lp
                                .column_bounds(cand.col)
                                .is_some_and(|lp_b| match forced_side {
                                    domain::Side::Lower => forced_val > lp_b.upper(),
                                    domain::Side::Upper => forced_val < lp_b.lower(),
                                });
                        if conflict_or_cross {
                            self.zero_gain_streak = 0;
                            self.table.note_sb_round_outcome(
                                branch::SbRoundOutcome::ImprovedBoundOrCutoff,
                                input.policy.sb_backoff,
                            );
                            self.pending
                                .sb_rounds
                                .push(branch::SbRoundOutcome::ImprovedBoundOrCutoff);
                            self.probe_cache.evict_node(node_key);
                            return Ok(super::LpSelectOutcome::PruneNode {
                                reason: branch::PruneReason::Infeasible,
                            });
                        }
                        if let Some(hold) = active_hold
                            && let Err(err) = lp.resume(&hold)
                        {
                            self.probe_cache.evict_node(node_key);
                            return Err(branch::BranchError::Session(err));
                        }
                        match lp.tighten_column(cand.col, forced_side, forced_val) {
                            Ok(bound::Tightened::Applied | bound::Tightened::Unchanged) => {}
                            Ok(bound::Tightened::Empty) => {
                                self.probe_cache.evict_node(node_key);
                                return Err(branch::BranchError::Invariant(invariant::Error::new(
                                    &"branch::select::lp_select::lp_box_desync",
                                )));
                            }
                            Err(err) => {
                                self.probe_cache.evict_node(node_key);
                                return Err(branch::BranchError::Session(err));
                            }
                        }
                        extra_fixings.push(branch::DomainBoundChange::new(
                            cand.col,
                            forced_side,
                            forced_val,
                        ));
                        self.scratch.probed.push(evaluated);
                        break;
                    }

                    if !from_cache
                        && (budget::cached_arm_is_productive(&evaluated.down, lp_ctx.parent_obj)
                            || budget::cached_arm_is_productive(&evaluated.up, lp_ctx.parent_obj))
                    {
                        live_sb_improved = true;
                    }
                    let both_unsolved = matches!(
                        evaluated.down,
                        strong_cache::CachedArmOutcome::Unsolved { .. }
                    ) && matches!(
                        evaluated.up,
                        strong_cache::CachedArmOutcome::Unsolved { .. }
                    );
                    if both_unsolved {
                        fails = fails.saturating_add(1);
                    } else {
                        let sc = evaluated.conditioned_score;
                        let improved = match best_probe_score {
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
                            best_probe_score = Some(sc);
                            fails = 0;
                        } else {
                            fails = fails.saturating_add(1);
                        }
                    }
                    self.scratch.probed.push(evaluated);
                }
            }
            if sb_frame.is_expired() && sb_frame.elapsed_sub_ticks() < hard_cap {
                self.probe_cache.evict_node(node_key);
                return Err(branch::BranchError::Stopped {
                    reason: clock::StopReason::WorkLimit,
                });
            }
            let _ = sb_frame.finish();

            // Cache-only re-entries (`probes_done == 0` and no forced fixing) solved no LP probe
            // and must not emit phantom ZeroGain cooldown rounds.
            if probes_done > 0 || !extra_fixings.is_empty() {
                let any_productive = live_sb_improved || !extra_fixings.is_empty();
                let outcome = if any_productive {
                    self.zero_gain_streak = 0;
                    branch::SbRoundOutcome::ImprovedBoundOrCutoff
                } else {
                    self.zero_gain_streak = self.zero_gain_streak.saturating_add(1);
                    branch::SbRoundOutcome::ZeroGain
                };
                self.table
                    .note_sb_round_outcome(outcome, input.policy.sb_backoff);
                self.pending.sb_rounds.push(outcome);
            }
        }

        if !extra_fixings.is_empty() {
            return Ok(super::LpSelectOutcome::TightenedResolve(extra_fixings));
        }

        if lp_ctx.lp_hold.is_none()
            && probes_done > 0
            && let Some(hold) = active_hold
            && let Err(err) = lp.resume(&hold)
        {
            self.probe_cache.evict_node(node_key);
            return Err(branch::BranchError::Session(err));
        }

        let lock_table = rt
            .learn_ctx
            .as_ref()
            .map(|lc| &lc.spec.0.problems.structure.locks);
        // Final selection pass: one open-bound check plus a probe lookup or pseudocost score
        // per eligible candidate.
        clock.record(
            clock::CounterFamily::Node,
            u64::try_from(eligible_len).unwrap_or(u64::MAX),
        );

        let sel_env = probe_eval::CandidateSelectionEnv {
            table: &self.table,
            steering: &self.steering,
            scoring: &eff_scoring,
            inc_presence,
            primal_urgency,
            pseudo_cap,
            lock_table,
        };
        let winner = if probes_done == 0 {
            if !need_rank_sort && self.scratch.probed.is_empty() {
                scoring::select_near_best_from_unsorted_entries(
                    &self.scratch.ranked,
                    input.candidates,
                    trail,
                    sel_env,
                )
            } else {
                scoring::select_near_best_from_ranked_entries(
                    &self.scratch.ranked,
                    input.candidates,
                    &self.scratch.probed,
                    trail,
                    sel_env,
                    &mut self.scratch.probe_order,
                    &mut self.scratch.eval_buf,
                )
            }
        } else {
            probe_eval::fill_eligible_indices(&input, &mut self.scratch.eligible);
            scoring::select_near_best_eligible_with_scratch(
                &self.scratch.eligible,
                input.candidates,
                &self.scratch.probed,
                trail,
                sel_env,
                &mut self.scratch.probe_order,
                &mut self.scratch.eval_buf,
            )
        };
        let Some(winner) = winner else {
            return Ok(super::LpSelectOutcome::TightenedResolve(extra_fixings));
        };
        let score_ppm = pseudocost::scoring::float_to_clamped_ppm(winner.raw_score);

        let cur_bounds = trail
            .bounds(winner.cand.col)
            .unwrap_or(winner.cand.current_bounds);
        let (floor_val, ceil_val) = kpc::split_bounds_around_lp(
            winner.cand.lp_value,
            cur_bounds.lower(),
            cur_bounds.upper(),
        );

        let (down_opt, up_opt) =
            if let Some(ep) = winner.probe_idx.and_then(|i| self.scratch.probed.get(i)) {
                (
                    ep.down
                        .model_bound_opt(lp_ctx.objective.as_ref(), lp_ctx.obj_offset),
                    ep.up
                        .model_bound_opt(lp_ctx.objective.as_ref(), lp_ctx.obj_offset),
                )
            } else if let Some((cached_d, cached_u)) = self.probe_cache.peek_child_bounds_opt(
                node_key,
                winner.cand.col,
                floor_val,
                ceil_val,
                lp_ctx.objective.as_ref(),
                lp_ctx.obj_offset,
            ) {
                (cached_d, cached_u)
            } else {
                (None, None)
            };
        rt.proof_bounds.down_proved_lb = down_opt.clone();
        rt.proof_bounds.up_proved_lb = up_opt.clone();
        let (down_est, up_est) = (
            down_opt.unwrap_or_else(number::Rational::zero),
            up_opt.unwrap_or_else(number::Rational::zero),
        );

        self.probe_cache.evict_node(node_key);
        let step = probe_eval::build_branch_step(
            winner.cand,
            score_ppm,
            winner.origin,
            (floor_val, ceil_val),
            (down_est, up_est),
            extra_fixings,
        );

        Ok(super::LpSelectOutcome::Branch(Box::new(step)))
    }
}
