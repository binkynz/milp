//! Post-rule completion resolution, lock-fixing sub-MIP follow-up, and cutoff jump polish.

use milp_core::clock;
use milp_model::kernel::{metrics, regime, structure, trail};
use milp_model::lp_bridge::session;
use milp_model::policy;

use crate as heur;
use crate::{adapter, dive, scheduler, suite_dispatch, suite_pre_lp, verify};

pub(super) struct CompletionPassCfg<'a> {
    pub(super) total_rules: usize,
    pub(super) idx: usize,
    pub(super) rule: heur::RuleFamily,
    pub(super) comp_seed: u64,
    pub(super) attempt_comp_cap: u64,
    pub(super) stage_comp_cap: u64,
    pub(super) had_incumbent: bool,
    pub(super) search_spent: u64,
    pub(super) lock_fixing_partial: Option<&'a adapter::context::LockFixingPartialFixing>,
}

pub(super) struct CompletionPassOut {
    pub(super) candidate: Option<heur::PrimalCandidate>,
    pub(super) comp_spent: u64,
    pub(super) comp_lp_sub: u64,
}

pub(super) struct CutoffJumpCtx<'a> {
    pub(super) req: &'a super::SuiteStageRequest<'a>,
    pub(super) st: &'a structure::Structure,
    pub(super) hints: dive::DiveHints<'a>,
    pub(super) local_boxes: Option<&'a [trail::ColBox]>,
    pub(super) nnz: usize,
}

impl super::HeurSuite {
    pub(super) fn resolve_deferred_completions(
        &mut self,
        req: &super::SuiteStageRequest<'_>,
        live_lp: Option<&mut session::LpSession>,
        skeletons: &mut Vec<verify::PendingSkeleton>,
        cfg: &CompletionPassCfg<'_>,
        comp_spent_total: &mut u64,
        clock: &mut clock::DetClock,
    ) -> Result<Option<CompletionPassOut>, heur::HeurError> {
        let has_resume = self
            .lp_ctx
            .completion
            .resumable(live_lp.is_some())
            .is_some();
        if (skeletons.is_empty() && !has_resume)
            || clock.is_frame_expired()
            || clock::CancelToken::any_cancelled(req.cancel)
        {
            return Ok(None);
        }

        verify::completion_stage::skeleton::rank_skeletons_by_int_obj(
            req.model,
            req.active_slot,
            skeletons,
            clock,
        );
        let resumed = if has_resume {
            self.lp_ctx.completion.take_pending()
        } else {
            None
        };
        let mut attempts: Vec<(
            verify::PendingSkeleton,
            Option<verify::CompletionBasis>,
            u64,
        )> = Vec::with_capacity(skeletons.len().saturating_add(1));
        attempts.extend(resumed.map(|p| (p.skeleton, Some(p.basis), p.invested_sub_ticks)));
        attempts.extend(skeletons.drain(..).map(|skel| (skel, None, 0)));
        let rem_comp = cfg.stage_comp_cap.saturating_sub(*comp_spent_total);
        // Keep one attempt in reserve for each later rule of the stage.
        let later_rules = u64::try_from(cfg.total_rules.saturating_sub(cfg.idx).saturating_sub(1))
            .unwrap_or(u64::MAX);
        // The completion leaves the following fixing sub-MIP the budget it is owed.
        let submip_owed = suite_pre_lp::lock_fixing_submip_budget(
            &self.heur_policy,
            req,
            cfg.rule,
            cfg.lock_fixing_partial,
            cfg.search_spent,
        );
        let headroom = clock
            .frame_budget_remaining_sub_ticks()
            .map_or(u64::MAX, |rem| rem.saturating_sub(submip_owed.unwrap_or(0)));
        let comp_cap = rem_comp
            .saturating_sub(cfg.attempt_comp_cap.saturating_mul(later_rules))
            .max(cfg.attempt_comp_cap.min(rem_comp))
            .min(headroom);
        if comp_cap > 0 {
            let weights = clock.weights();
            let comp_mark = crate::adapter::context::HeurClockMark::start(clock);
            let mut comp_frame = clock.push_frame_sub_ticks(comp_cap);
            let mut best_comp: Option<heur::PrimalCandidate> = None;
            let mut best_comp_rank = None;
            let mut live_lp = live_lp;
            for (skel, warm, invested) in attempts {
                let overhead = verify::completion_stage::skeleton::completion_overhead_sub_ticks(
                    req.model,
                    live_lp.as_deref(),
                    warm.as_ref(),
                    weights,
                );
                // An attempt whose fixed overhead does not fit makes no progress.
                if comp_frame.is_expired()
                    || comp_frame
                        .budget_remaining_sub_ticks()
                        .is_some_and(|rem| rem <= overhead)
                    || clock::CancelToken::any_cancelled(req.cancel)
                {
                    if let Some(basis) = warm {
                        self.lp_ctx.completion.park(verify::PendingCompletion {
                            skeleton: skel,
                            basis,
                            invested_sub_ticks: invested,
                        });
                    }
                    break;
                }
                let attempt_t0 = comp_frame.elapsed_sub_ticks();
                let grant = self
                    .lp_ctx
                    .completion
                    .grant_sub_ticks(cfg.comp_seed, invested)
                    .saturating_add(overhead);
                let attempt = verify::completion_stage::skeleton::complete_pending_skeleton(
                    req.model,
                    &skel,
                    verify::completion_stage::skeleton::SkeletonCompletionCtx {
                        lp_policy: &self.lp_policy,
                        live_lp: live_lp.as_deref_mut(),
                        warm: warm.as_ref(),
                        work_cap: clock::QuantizedCap::from_sub_ticks(grant),
                        cancel: req.cancel,
                    },
                    comp_frame.clock_mut(),
                )?;
                let attempt_spent = comp_frame.elapsed_sub_ticks().saturating_sub(attempt_t0);
                self.lp_ctx
                    .completion
                    .record(invested, attempt_spent, attempt.end);
                if let Some(basis) = attempt.resume_basis {
                    self.lp_ctx.completion.park(verify::PendingCompletion {
                        skeleton: skel,
                        basis,
                        invested_sub_ticks: invested.saturating_add(attempt_spent),
                    });
                }
                if let Some(c) = attempt.candidate {
                    let cand_rank = verify::evaluate_all_objectives(req.model, &c.values);
                    if best_comp_rank.as_ref().is_none_or(|prev| cand_rank < *prev) {
                        best_comp = Some(c);
                        best_comp_rank = Some(cand_rank);
                        if !cfg.had_incumbent {
                            break;
                        }
                    }
                }
            }
            let _ = comp_frame.finish();
            let (comp_spent, comp_lp_sub) = comp_mark.finish(clock);
            *comp_spent_total = comp_spent_total.saturating_add(comp_spent);
            return Ok(Some(CompletionPassOut {
                candidate: best_comp,
                comp_spent,
                comp_lp_sub,
            }));
        } else if let Some((skeleton, Some(basis), invested_sub_ticks)) =
            attempts.into_iter().next()
        {
            self.lp_ctx.completion.park(verify::PendingCompletion {
                skeleton,
                basis,
                invested_sub_ticks,
            });
        }

        Ok(None)
    }

    pub(super) fn maybe_run_lock_fixing_submip(
        &mut self,
        req: &super::SuiteStageRequest<'_>,
        rule: heur::RuleFamily,
        lock_partial_fixing: Option<adapter::context::LockFixingPartialFixing>,
        search_spent: &mut u64,
        rule_spent_total: &mut u64,
        clock: &mut clock::DetClock,
    ) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
        let Some(avail_fix_budget) = suite_pre_lp::lock_fixing_submip_budget(
            &self.heur_policy,
            req,
            rule,
            lock_partial_fixing.as_ref(),
            *search_spent,
        ) else {
            return Ok(None);
        };
        let Some(pf) = lock_partial_fixing else {
            return Ok(None);
        };
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(req.cancel) {
            return Ok(None);
        }
        let keep = pf.fixed.len().min(pf.free_integers.div_ceil(2));
        let Some(prefix) = pf.fixed.get(..keep) else {
            return Ok(None);
        };

        let (sub_out, fix_spent, fix_lp_sub) = suite_pre_lp::run_pre_lp_fixing_submip(
            req,
            &self.heur_policy,
            &self.lp_policy,
            prefix,
            avail_fix_budget,
            clock,
        )?;
        *search_spent = search_spent.saturating_add(fix_spent);
        *rule_spent_total = rule_spent_total.saturating_add(fix_spent);
        self.last_stage_work.total_sub_ticks = self
            .last_stage_work
            .total_sub_ticks
            .saturating_add(fix_spent);
        self.last_stage_work.sub_mip_sub_ticks = self
            .last_stage_work
            .sub_mip_sub_ticks
            .saturating_add(fix_spent);
        self.last_stage_work.heur_lp_sub_ticks = self
            .last_stage_work
            .heur_lp_sub_ticks
            .saturating_add(fix_lp_sub);
        if let Some(sub_cand) = sub_out.candidate {
            return Ok(Some(sub_cand));
        }

        if sub_out.presolve_infeasible
            && prefix.len() > 1
            && !clock.is_frame_expired()
            && !clock::CancelToken::any_cancelled(req.cancel)
        {
            let retry_cap = avail_fix_budget.saturating_sub(fix_spent);
            if retry_cap > 0
                && let Some(half_prefix) = prefix.get(..prefix.len() / 2)
            {
                let (retry_out, retry_spent, retry_lp_sub) =
                    suite_pre_lp::run_pre_lp_fixing_submip(
                        req,
                        &self.heur_policy,
                        &self.lp_policy,
                        half_prefix,
                        retry_cap,
                        clock,
                    )?;
                *search_spent = search_spent.saturating_add(retry_spent);
                *rule_spent_total = rule_spent_total.saturating_add(retry_spent);
                self.last_stage_work.total_sub_ticks = self
                    .last_stage_work
                    .total_sub_ticks
                    .saturating_add(retry_spent);
                self.last_stage_work.sub_mip_sub_ticks = self
                    .last_stage_work
                    .sub_mip_sub_ticks
                    .saturating_add(retry_spent);
                self.last_stage_work.heur_lp_sub_ticks = self
                    .last_stage_work
                    .heur_lp_sub_ticks
                    .saturating_add(retry_lp_sub);
                if let Some(retry_cand) = retry_out.candidate {
                    return Ok(Some(retry_cand));
                }
            }
        }

        Ok(None)
    }

    pub(super) fn maybe_run_post_inc_cutoff_jump(
        &mut self,
        ctx: &CutoffJumpCtx<'_>,
        search_spent: &mut u64,
        stage_delta: &mut scheduler::SchedulerDelta,
        discovered: &mut Vec<heur::PrimalCandidate>,
        clock: &mut clock::DetClock,
    ) -> Result<(), heur::HeurError> {
        let CutoffJumpCtx {
            req,
            st,
            hints,
            local_boxes,
            nnz,
        } = *ctx;
        let rem_for_jump = req
            .stage_budget_sub_ticks
            .map(|cap| cap.saturating_sub(*search_spent));
        if rem_for_jump == Some(0) {
            return Ok(());
        }
        let nnz_u64 = u64::try_from(nnz).unwrap_or(1);
        let gap_factor = (0.25 + 0.75 * req.regime.steering().normalized_gap).clamp(0.25, 1.0);
        let scaled_nnz_sub = scheduler::account::scale_sub_ticks(
            clock::DetClock::work_units_to_sub_ticks(nnz_u64.saturating_mul(4)),
            gap_factor,
        );
        let short_raw = scaled_nnz_sub.max(clock::DetClock::work_units_to_sub_ticks(512));
        let jump_cap = self.scheduler.scale_rule_budget(
            heur::RuleFamily::CutoffJump,
            rem_for_jump
                .map_or(short_raw, |rem| short_raw.min(rem))
                .max(1),
        );
        if jump_cap == 0 {
            return Ok(());
        }
        let jump_budget = policy::DetBudget::from_sub_ticks(jump_cap);
        let (jump_res, jump_spent, jump_lp_sub) = suite_dispatch::dispatch_rule_in_frame(
            suite_dispatch::RuleDispatchSpec {
                rule: heur::RuleFamily::CutoffJump,
                budget: jump_budget,
                heur_policy: &self.heur_policy,
                lp_policy: self.lp_policy,
                defer_completion: false,
                incumbent_state: regime::IncumbentState::Present,
                use_live_lp: false,
            },
            req,
            st,
            suite_dispatch::DispatchShared {
                pool: &self.pool,
                shared_model: self.lp_ctx.shared_model.as_ref(),
                root_prop: self.lp_ctx.root_prop.as_ref(),
                warm_basis: self.lp_ctx.warm_basis.as_ref(),
                lowered: self.lp_ctx.lowered.as_ref(),
                root_point: suite_dispatch::root_point_hint(
                    hints,
                    self.lp_ctx.root_point.as_deref(),
                ),
                pseudocosts: hints.pseudocosts,
                local_boxes,
                pre_lp_seed: self.lp_ctx.pre_lp_seed.as_deref(),
                live_lp: None,
                root_row_duals: None,
                lp_cost_hint_sub_ticks: self.lp_ctx.lp_cost_hint_sub_ticks,
            },
            clock,
        )?;
        *search_spent = search_spent.saturating_add(jump_spent);
        self.last_stage_work.total_sub_ticks = self
            .last_stage_work
            .total_sub_ticks
            .saturating_add(jump_spent);
        self.last_stage_work.heur_lp_sub_ticks = self
            .last_stage_work
            .heur_lp_sub_ticks
            .saturating_add(jump_lp_sub);

        let jump_cand = match jump_res.outcome {
            heur::HeurOutcome::Candidate(c) => Some(c),
            heur::HeurOutcome::Multiple(mut list) => list.pop(),
            heur::HeurOutcome::NoCandidate => None,
        };
        let (jump_outcome, jump_frac) = if let Some(jc) = jump_cand {
            let (inserted, jump_improved, frac) = self.insert_and_score_candidate(req, jc.clone());
            if inserted && jump_improved {
                discovered.push(jc);
                (scheduler::IncumbentOutcome::FoundIncumbent, frac)
            } else {
                (scheduler::IncumbentOutcome::NoImprovement, 0.0)
            }
        } else {
            (scheduler::IncumbentOutcome::NoImprovement, 0.0)
        };
        let node_lp_sub = req.metrics.phase_sub_ticks(metrics::Phase::NodeLp);
        let root_lp_sub = req.metrics.phase_sub_ticks(metrics::Phase::RootLp);
        let jump_lp_axis = scheduler::tree_lp_axis_sub_ticks(false, node_lp_sub, root_lp_sub);
        stage_delta.record_rule_outcome(
            req.stage,
            Some(heur::RuleFamily::CutoffJump),
            jump_outcome,
            jump_frac,
            jump_spent,
            jump_lp_axis,
        );
        if req.stage == heur::ExecutionStage::Tree {
            stage_delta.record_tree_work(jump_spent);
        }

        Ok(())
    }

    /// Inserts `cand` into the pool and reports `(inserted, improved_best, gap_closed_frac)`
    /// using full lexicographic `rank_objectives` comparisons across active objective levels.
    pub(super) fn insert_and_score_candidate(
        &mut self,
        req: &super::SuiteStageRequest<'_>,
        cand: heur::PrimalCandidate,
    ) -> (bool, bool, f64) {
        let prev_best_rank = self.pool.best().map(|e| e.rank_objectives.clone());
        let inserted = self.pool.insert(req.model, cand);
        if !inserted {
            return (false, false, 0.0);
        }
        let Some(new_best) = self.pool.best() else {
            return (true, false, 0.0);
        };
        let improved_best = prev_best_rank
            .as_ref()
            .is_none_or(|prev| new_best.rank_objectives < *prev);
        let gap_closed_frac = if !improved_best {
            0.0
        } else if let Some(prev) = prev_best_rank.as_ref() {
            let first_diff = prev
                .iter()
                .zip(new_best.rank_objectives.iter())
                .enumerate()
                .find_map(|(slot, (old_v, new_v))| {
                    (new_v != old_v).then_some((slot, old_v, new_v))
                });
            match first_diff {
                Some((slot, old_v, new_v)) => {
                    // Only apply the LP dual bound when the improved lex level matches `active_slot`.
                    let dual = (slot == req.active_slot)
                        .then_some(self.lp_ctx.dual_bound)
                        .flatten();
                    scheduler::compute_improvement_frac_and_ppm(Some(old_v), new_v, dual).0
                }
                None => 0.0,
            }
        } else {
            1.0
        };

        (true, improved_best, gap_closed_frac)
    }
}
