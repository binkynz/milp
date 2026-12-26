//! Post-rule completion resolution, lock-fixing sub-MIP follow-up, and cutoff jump polish.

use milp_core::{clock, problem, util};
use milp_model::kernel::regime;
use milp_model::lp_bridge::session;
use milp_model::policy;

use super::execute::{RuleCall, StageCtx, StageProgress};
use crate as heur;
use crate::adapter::context::{HeurClockMark, LockFixingPartialFixing};
use crate::verify::completion_stage::skeleton;
use crate::{scheduler, submip, suite_dispatch, suite_pre_lp, verify};

pub(super) struct CompletionPassOut {
    pub(super) candidate: Option<heur::PrimalCandidate>,
    pub(super) comp_spent: u64,
}

/// A skeleton awaiting its continuous completion.
struct CompletionAttempt {
    skeleton: verify::PendingSkeleton,
    /// Basis an earlier interrupted attempt reached.
    warm: Option<verify::CompletionBasis>,
    invested_sub_ticks: u64,
}

impl CompletionAttempt {
    /// Parks an interrupted attempt again; a fresh one is dropped.
    fn park(self, account: &mut verify::CompletionAccount) {
        if let Some(basis) = self.warm {
            account.park(verify::PendingCompletion {
                skeleton: self.skeleton,
                basis,
                invested_sub_ticks: self.invested_sub_ticks,
            });
        }
    }
}

impl super::HeurSuite {
    /// Completes the skeletons `run` deferred, after an attempt parked earlier. Returns `None`
    /// when there is nothing to complete or no work for it.
    pub(super) fn resolve_deferred_completions(
        &mut self,
        ctx: &StageCtx<'_>,
        call: RuleCall,
        live_lp: Option<&mut session::LpSession>,
        run: &mut heur::HeurExecResult,
        progress: &mut StageProgress,
        clock: &mut clock::DetClock,
    ) -> Result<Option<CompletionPassOut>, heur::HeurError> {
        let has_resume = self
            .lp_ctx
            .completion
            .resumable(live_lp.is_some())
            .is_some();
        if (run.skeletons.is_empty() && !has_resume) || ctx.is_stopped(clock) {
            return Ok(None);
        }

        skeleton::rank_skeletons_by_int_obj(
            ctx.req.model,
            ctx.req.active_slot,
            &mut run.skeletons,
            clock,
        );
        let resumed = if has_resume {
            self.lp_ctx.completion.take_pending()
        } else {
            None
        };
        let mut attempts = Vec::with_capacity(run.skeletons.len().saturating_add(1));
        attempts.extend(resumed.map(|p| CompletionAttempt {
            skeleton: p.skeleton,
            warm: Some(p.basis),
            invested_sub_ticks: p.invested_sub_ticks,
        }));
        attempts.extend(run.skeletons.drain(..).map(|skeleton| CompletionAttempt {
            skeleton,
            warm: None,
            invested_sub_ticks: 0,
        }));

        let partial = run.lock_fixing_partial.as_ref();
        let comp_cap = self.completion_pass_cap(ctx, call, partial, progress, clock);
        if comp_cap == 0 {
            if let Some(first) = attempts.into_iter().next() {
                first.park(&mut self.lp_ctx.completion);
            }
            return Ok(None);
        }
        let mark = HeurClockMark::start(clock);
        let mut frame = clock.push_frame_sub_ticks(comp_cap);
        let stop_on_first = !ctx.has_incumbent && progress.discovered.is_empty();
        let candidate = self.run_attempts(ctx, attempts, live_lp, stop_on_first, &mut frame)?;
        let _ = frame.finish();
        let (comp_spent, comp_lp_sub) = mark.finish(clock);
        progress.comp_spent = progress.comp_spent.saturating_add(comp_spent);
        self.last_stage_work.add(comp_spent, comp_lp_sub);

        Ok(Some(CompletionPassOut {
            candidate,
            comp_spent,
        }))
    }

    /// Work the completions after `call` may spend.
    fn completion_pass_cap(
        &self,
        ctx: &StageCtx<'_>,
        call: RuleCall,
        partial: Option<&LockFixingPartialFixing>,
        progress: &StageProgress,
        clock: &clock::DetClock,
    ) -> u64 {
        let caps = &ctx.completion;
        let left = caps.stage.saturating_sub(progress.comp_spent);
        // The completion leaves the following fixing sub-MIP the budget it is owed.
        let submip_owed = suite_pre_lp::lock_fixing_submip_budget(
            &self.heur_policy,
            ctx.req,
            call.rule,
            partial,
            progress.search_spent,
        );
        let headroom = clock
            .frame_budget_remaining_sub_ticks()
            .map_or(u64::MAX, |rem| rem.saturating_sub(submip_owed.unwrap_or(0)));
        // Keep one attempt in reserve for each later rule of the stage.
        let reserve = caps.attempt.saturating_mul(util::sat_u64(call.later_rules));

        left.saturating_sub(reserve)
            .max(caps.attempt.min(left))
            .min(headroom)
    }

    /// Completes `attempts` in order until `frame` cannot hold the next one. Returns the best
    /// candidate, or the first one with `stop_on_first`.
    fn run_attempts(
        &mut self,
        ctx: &StageCtx<'_>,
        attempts: Vec<CompletionAttempt>,
        mut live_lp: Option<&mut session::LpSession>,
        stop_on_first: bool,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
        let req = ctx.req;
        let account = &mut self.lp_ctx.completion;
        let weights = frame.clock_mut().weights();
        let mut best = None;
        let mut best_rank = None;
        for attempt in attempts {
            let overhead = skeleton::completion_overhead_sub_ticks(
                req.model,
                live_lp.as_deref(),
                attempt.warm.as_ref(),
                weights,
            );
            // An attempt whose fixed overhead does not fit makes no progress.
            if frame.is_expired()
                || frame
                    .budget_remaining_sub_ticks()
                    .is_some_and(|rem| rem <= overhead)
                || clock::CancelToken::any_cancelled(req.cancel)
            {
                attempt.park(account);
                break;
            }
            let begun = frame.elapsed_sub_ticks();
            let invested = attempt.invested_sub_ticks;
            let grant = account
                .grant_sub_ticks(ctx.completion.seed, invested)
                .saturating_add(overhead);
            let done = skeleton::complete_pending_skeleton(
                req.model,
                &attempt.skeleton,
                skeleton::SkeletonCompletionCtx {
                    lp_policy: &self.lp_policy,
                    live_lp: live_lp.as_deref_mut(),
                    warm: attempt.warm.as_ref(),
                    work_cap: clock::QuantizedCap::from_sub_ticks(grant),
                    cancel: req.cancel,
                },
                frame.clock_mut(),
            )?;
            let spent = frame.elapsed_sub_ticks().saturating_sub(begun);
            account.record(invested, spent, done.end);
            if let Some(basis) = done.resume_basis {
                account.park(verify::PendingCompletion {
                    skeleton: attempt.skeleton,
                    basis,
                    invested_sub_ticks: invested.saturating_add(spent),
                });
            }
            let Some(cand) = done.candidate else {
                continue;
            };
            let rank = verify::evaluate_all_objectives(req.model, &cand.values);
            if best_rank.as_ref().is_none_or(|prev| rank < *prev) {
                best = Some(cand);
                best_rank = Some(rank);
                if stop_on_first {
                    break;
                }
            }
        }

        Ok(best)
    }

    /// Solves the sub-MIP on the first half of the free integers that lock fixing fixed, and on
    /// half of those when the first one is infeasible in presolve.
    pub(super) fn maybe_run_lock_fixing_submip(
        &mut self,
        ctx: &StageCtx<'_>,
        rule: heur::RuleFamily,
        partial: &LockFixingPartialFixing,
        rule_spent: &mut u64,
        progress: &mut StageProgress,
        clock: &mut clock::DetClock,
    ) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
        let Some(budget) = suite_pre_lp::lock_fixing_submip_budget(
            &self.heur_policy,
            ctx.req,
            rule,
            Some(partial),
            progress.search_spent,
        ) else {
            return Ok(None);
        };
        if ctx.is_stopped(clock) {
            return Ok(None);
        }
        let keep = partial.fixed.len().min(partial.free_integers.div_ceil(2));
        let Some(prefix) = partial.fixed.get(..keep) else {
            return Ok(None);
        };

        let (first, spent) = self.run_fixing_submip(ctx, prefix, budget, progress, clock)?;
        *rule_spent = rule_spent.saturating_add(spent);
        let retry_cap = budget.saturating_sub(spent);
        if first.candidate.is_some()
            || !first.presolve_infeasible
            || prefix.len() <= 1
            || retry_cap == 0
            || ctx.is_stopped(clock)
        {
            return Ok(first.candidate);
        }
        let Some(half) = prefix.get(..prefix.len() / 2) else {
            return Ok(None);
        };
        let (retry, spent) = self.run_fixing_submip(ctx, half, retry_cap, progress, clock)?;
        *rule_spent = rule_spent.saturating_add(spent);

        Ok(retry.candidate)
    }

    /// Solves the sub-MIP with `fixed` and returns its outcome with the work spent.
    fn run_fixing_submip(
        &mut self,
        ctx: &StageCtx<'_>,
        fixed: &[(problem::column::Id, i64)],
        cap_sub_ticks: u64,
        progress: &mut StageProgress,
        clock: &mut clock::DetClock,
    ) -> Result<(submip::SubMipOutcome, u64), heur::HeurError> {
        let (out, spent, lp_sub) = suite_pre_lp::run_pre_lp_fixing_submip(
            ctx.req,
            &self.heur_policy,
            &self.lp_policy,
            fixed,
            cap_sub_ticks,
            clock,
        )?;
        progress.search_spent = progress.search_spent.saturating_add(spent);
        self.last_stage_work.add(spent, lp_sub);
        self.last_stage_work.add_sub_mip(spent);

        Ok((out, spent))
    }

    /// Short CutoffJump run around a new incumbent, within what is left of the stage budget.
    pub(super) fn maybe_run_post_inc_cutoff_jump(
        &mut self,
        ctx: &StageCtx<'_>,
        progress: &mut StageProgress,
        clock: &mut clock::DetClock,
    ) -> Result<(), heur::HeurError> {
        let rule = heur::RuleFamily::CutoffJump;
        let req = ctx.req;
        let left = req
            .stage_budget_sub_ticks
            .map(|cap| cap.saturating_sub(progress.search_spent));
        if left == Some(0) {
            return Ok(());
        }
        let nnz = util::sat_u64(req.model.total_nnz().max(1));
        let gap_factor = (0.25 + 0.75 * req.regime.steering().normalized_gap).clamp(0.25, 1.0);
        let scaled_nnz_sub = scheduler::account::scale_sub_ticks(
            clock::DetClock::work_units_to_sub_ticks(nnz.saturating_mul(4)),
            gap_factor,
        );
        let short_raw = scaled_nnz_sub.max(clock::DetClock::work_units_to_sub_ticks(512));
        let jump_cap = self.scheduler.scale_rule_budget(
            rule,
            left.map_or(short_raw, |rem| short_raw.min(rem)).max(1),
        );
        if jump_cap == 0 {
            return Ok(());
        }

        let (mut run, spent, lp_sub) = suite_dispatch::dispatch_rule_in_frame(
            suite_dispatch::RuleDispatchSpec {
                rule,
                budget: policy::DetBudget::from_sub_ticks(jump_cap),
                heur_policy: &self.heur_policy,
                lp_policy: self.lp_policy,
                defer_completion: false,
                incumbent_state: regime::IncumbentState::Present,
                use_live_lp: false,
            },
            req,
            ctx.st,
            self.dispatch_shared(ctx),
            clock,
        )?;
        progress.search_spent = progress.search_spent.saturating_add(spent);
        self.last_stage_work.add(spent, lp_sub);

        let (mut improved, mut gap_closed_frac) = (false, 0.0);
        if let Some(cand) = run.outcome.take_candidate() {
            (_, improved, gap_closed_frac) = self.insert_and_score_candidate(req, cand.clone());
            if improved {
                progress.discovered.push(cand);
            }
        }
        progress.record_outcome(ctx, rule, (improved, gap_closed_frac), spent);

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
