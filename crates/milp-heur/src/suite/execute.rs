//! Stage execution loop coordinating rule budgeting, dispatch, completion, and deltas.

use milp_core::{clock, util};
use milp_model::kernel::{regime, structure, trail};
use milp_model::lp_bridge::session;
use milp_model::policy;

use super::allowance::{Allowance, StageCosts};
use crate as heur;
use crate::verify::completion_stage::{self, skeleton};
use crate::{adapter, dive, scheduler, suite_dispatch, verify};

/// What every rule of a stage shares.
pub(super) struct StageCtx<'a> {
    pub(super) req: &'a super::SuiteStageRequest<'a>,
    pub(super) st: &'a structure::Structure,
    pub(super) hints: dive::DiveHints<'a>,
    pub(super) local_boxes: Option<&'a [trail::ColBox]>,
    pub(super) costs: StageCosts,
    pub(super) completion: CompletionCaps,
    pub(super) total_rules: usize,
    /// Whether an incumbent was known when the stage began.
    pub(super) has_incumbent: bool,
}

impl StageCtx<'_> {
    pub(super) fn is_stopped(&self, clock: &clock::DetClock) -> bool {
        clock.is_frame_expired() || clock::CancelToken::any_cancelled(self.req.cancel)
    }
}

/// Completion work of a stage; all zero for a pure-integer model.
#[derive(Default)]
pub(super) struct CompletionCaps {
    /// Reference cost of one completion.
    pub(super) seed: u64,
    /// Grant of a fresh attempt with its overhead.
    pub(super) attempt: u64,
    /// Total over the stage.
    pub(super) stage: u64,
}

/// What the rules of a stage have found and spent so far.
#[derive(Default)]
pub(super) struct StageProgress {
    pub(super) discovered: Vec<heur::PrimalCandidate>,
    pub(super) delta: scheduler::SchedulerDelta,
    pub(super) search_spent: u64,
    pub(super) comp_spent: u64,
    ran_cutoff_polish: bool,
}

impl StageProgress {
    /// Reports a finished rule to the scheduler: whether it improved the incumbent, which share of
    /// the gap that closed, and what it spent.
    pub(super) fn record_outcome(
        &mut self,
        ctx: &StageCtx<'_>,
        rule: heur::RuleFamily,
        (improved, gap_closed_frac): (bool, f64),
        spent: u64,
    ) {
        let outcome = if improved {
            scheduler::IncumbentOutcome::FoundIncumbent
        } else {
            scheduler::IncumbentOutcome::NoImprovement
        };
        let lp_axis = scheduler::tree_lp_axis_sub_ticks(
            rule.lns_class() == heur::LnsClass::Lns,
            ctx.costs.node_lp_sub,
            ctx.costs.root_lp_sub,
        );
        self.delta.record_rule_outcome(
            ctx.req.stage,
            Some(rule),
            outcome,
            gap_closed_frac,
            spent,
            lp_axis,
        );
        if ctx.req.stage == heur::ExecutionStage::Tree {
            self.delta.record_tree_work(spent);
        }
    }
}

/// One scheduled rule run.
#[derive(Clone, Copy)]
pub(super) struct RuleCall {
    pub(super) rule: heur::RuleFamily,
    pub(super) budget: policy::DetBudget,
    /// Rules of the stage still to come after this one.
    pub(super) later_rules: usize,
}

impl super::HeurSuite {
    /// Runs the scheduled heuristic rules for one stage using an optional live LP session.
    pub fn run_rules_with_live_lp(
        &mut self,
        req: super::SuiteStageRequest<'_>,
        hints: dive::DiveHints<'_>,
        local_boxes: Option<&[trail::ColBox]>,
        mut live_lp: Option<&mut session::LpSession>,
        clock: &mut clock::DetClock,
    ) -> Result<Vec<heur::PrimalCandidate>, heur::HeurError> {
        self.cache_root_point(&req, hints, clock);
        self.last_stage_work = super::StageWorkSummary::default();
        self.last_delta = scheduler::SchedulerDelta::new();
        if self.heur_policy.enabled == policy::Switch::Off
            || clock.is_frame_expired()
            || clock::CancelToken::any_cancelled(req.cancel)
        {
            return Ok(Vec::new());
        }

        let has_incumbent = self.knows_incumbent(&req);
        let costs = StageCosts::measure(&req, self.lp_ctx.lp_cost_hint_sub_ticks, clock);
        let rules = self.stage_rules(&req, &costs, has_incumbent);
        let Some(st) = completion_stage::structure_or_extract(req.model, req.structure, clock)
        else {
            return Ok(Vec::new());
        };
        let ctx = StageCtx {
            req: &req,
            st: &st,
            hints,
            local_boxes,
            costs,
            completion: self.completion_caps(&req, live_lp.as_deref(), rules.len(), clock),
            total_rules: rules.len(),
            has_incumbent,
        };
        let mut progress = StageProgress::default();
        for (idx, rule) in rules.into_iter().enumerate() {
            if ctx.is_stopped(clock)
                || (req.regime.is_gap_closed() && req.stage != heur::ExecutionStage::Polish)
            {
                break;
            }
            let rules_left = ctx.total_rules.saturating_sub(idx).max(1);
            let budget = match self.rule_allowance(
                &req,
                &ctx.costs,
                rule,
                util::sat_u64(rules_left),
                progress.search_spent,
            ) {
                Allowance::Run(budget) => budget,
                Allowance::Skip => continue,
                Allowance::StageSpent => break,
            };
            let call = RuleCall {
                rule,
                budget,
                later_rules: rules_left.saturating_sub(1),
            };
            let improved =
                self.run_rule(&ctx, call, live_lp.as_deref_mut(), &mut progress, clock)?;
            if req.stage == heur::ExecutionStage::PreLp && !progress.discovered.is_empty() {
                break;
            }
            if improved
                && !progress.ran_cutoff_polish
                && self.wants_cutoff_polish(&ctx, rule, clock)
            {
                progress.ran_cutoff_polish = true;
                self.maybe_run_post_inc_cutoff_jump(&ctx, &mut progress, clock)?;
            }
        }

        self.scheduler.merge_delta(&progress.delta);
        self.last_delta = progress.delta;

        Ok(progress.discovered)
    }

    /// Keeps the root LP point for later stages, from the hints or the root relaxation.
    fn cache_root_point(
        &mut self,
        req: &super::SuiteStageRequest<'_>,
        hints: dive::DiveHints<'_>,
        clock: &mut clock::DetClock,
    ) {
        if let Some(root_pt) = hints.root_point {
            // The slice compare touches up to every entry; a refresh copies them all.
            let mut touched = root_pt.len();
            if self.lp_ctx.root_point.as_deref() != Some(root_pt) {
                self.lp_ctx.root_point = Some(root_pt.to_vec());
                touched = touched.saturating_add(root_pt.len());
            }
            clock.record_scan(touched.max(1));
        } else if req.stage == heur::ExecutionStage::Root
            && self.lp_ctx.root_point.is_none()
            && let Some(rel) = req.relaxation
        {
            let cached: Vec<f64> = req
                .model
                .columns()
                .iter()
                .map(|spec| rel.value(spec.id).unwrap_or(0.0))
                .collect();
            clock.record_scan(cached.len().max(1));
            self.lp_ctx.root_point = Some(cached);
        }
    }

    /// Whether this suite holds an incumbent or, in the tree, the search does.
    fn knows_incumbent(&self, req: &super::SuiteStageRequest<'_>) -> bool {
        self.pool.best().is_some()
            || (req.stage == heur::ExecutionStage::Tree
                && req.regime.incumbent_state().is_present())
    }

    /// The rules of the stage whose inputs are ready, in running order.
    fn stage_rules(
        &self,
        req: &super::SuiteStageRequest<'_>,
        costs: &StageCosts,
        has_incumbent: bool,
    ) -> Vec<heur::RuleFamily> {
        let mut rules = match req.selected_rules {
            Some(explicit) => explicit.to_vec(),
            None => suite_dispatch::select_rules_for_stage(
                &self.scheduler,
                &self.pool,
                &self.heur_policy,
                suite_dispatch::StageSelectionInput {
                    stage: req.stage,
                    has_incumbent,
                    has_local_inc: self.pool.best().is_some(),
                    regime: req.regime,
                    has_lp: req.relaxation.is_some(),
                    node_lp_sub: costs.node_lp_sub,
                    root_lp_sub: costs.root_lp_sub,
                    lns_prior: costs.lns_prior,
                    nnz: req.model.total_nnz(),
                },
            ),
        };
        rules.retain(|&rule| {
            suite_dispatch::rule_inputs_ready(
                &self.scheduler,
                &self.pool,
                &self.heur_policy,
                rule,
                req.relaxation,
            )
        });
        if req.stage == heur::ExecutionStage::Root {
            self.rank_root_lns_rules(&mut rules, costs.lns_prior);
        }

        rules
    }

    /// Every rule of the stage earns one completion attempt; unused attempts flow forward.
    fn completion_caps(
        &self,
        req: &super::SuiteStageRequest<'_>,
        live_lp: Option<&session::LpSession>,
        total_rules: usize,
        clock: &clock::DetClock,
    ) -> CompletionCaps {
        if !req.model.has_continuous_columns() {
            return CompletionCaps::default();
        }
        let seed = adapter::sibling_completion_cap_for_policy(
            req.model,
            req.metrics,
            &self.lp_policy,
            self.lp_ctx.lp_cost_hint_sub_ticks,
        );
        let completion = &self.lp_ctx.completion;
        // An attempt is granted its share of the completion plus its own priced overhead.
        let attempt_cap = |warm: Option<&verify::CompletionBasis>, invested: u64| {
            completion.grant_sub_ticks(seed, invested).saturating_add(
                skeleton::completion_overhead_sub_ticks(req.model, live_lp, warm, clock.weights()),
            )
        };
        let attempt = attempt_cap(None, 0);
        // A parked attempt is owed its own grant on top of the fresh attempts.
        let resume_extra = completion.resumable(live_lp.is_some()).map_or(0, |parked| {
            attempt_cap(Some(&parked.basis), parked.invested_sub_ticks).saturating_sub(attempt)
        });

        CompletionCaps {
            seed,
            attempt,
            stage: attempt
                .saturating_mul(util::sat_u64(total_rules.max(1)))
                .saturating_add(resume_extra),
        }
    }

    /// Runs one rule with the completions and the fixing sub-MIP it leads to. Returns `true` when
    /// it improved the incumbent.
    fn run_rule(
        &mut self,
        ctx: &StageCtx<'_>,
        call: RuleCall,
        mut live_lp: Option<&mut session::LpSession>,
        progress: &mut StageProgress,
        clock: &mut clock::DetClock,
    ) -> Result<bool, heur::HeurError> {
        let rule = call.rule;
        let (mut run, spent, lp_sub) =
            self.dispatch_rule(ctx, call, live_lp.as_deref_mut(), clock)?;
        progress
            .delta
            .record_submip_reach(rule, spent, run.submip_reach);
        progress.search_spent = progress.search_spent.saturating_add(spent);
        self.last_stage_work.add(spent, lp_sub);
        if rule.lns_class() == heur::LnsClass::Lns {
            self.last_stage_work.add_sub_mip(spent);
        }

        let mut cand = run.outcome.take_candidate();
        let mut rule_spent = spent;
        // Decoupled sibling ClockFrame for mixed-integer continuous LP completion; an
        // attempt interrupted on its budget resumes first from the basis it reached.
        if cand.is_none()
            && let Some(done) =
                self.resolve_deferred_completions(ctx, call, live_lp, &mut run, progress, clock)?
        {
            rule_spent = rule_spent.saturating_add(done.comp_spent);
            cand = done.candidate;
        }

        // Independent sibling SubMip fixing pass when LockFixing fixes >= 50% of free integers.
        let mut partial = run.lock_fixing_partial;
        if let Some(seed) = partial.as_mut().and_then(|pf| pf.seed.take()) {
            self.lp_ctx.pre_lp_seed = Some(seed);
        }
        if cand.is_none()
            && let Some(partial) = partial
        {
            cand = self.maybe_run_lock_fixing_submip(
                ctx,
                rule,
                &partial,
                &mut rule_spent,
                progress,
                clock,
            )?;
        }

        let (mut improved, mut gap_closed_frac) = (false, 0.0);
        if let Some(cand) = cand {
            let inserted;
            (inserted, improved, gap_closed_frac) =
                self.insert_and_score_candidate(ctx.req, cand.clone());
            if inserted {
                progress.discovered.push(cand);
            }
        }
        progress.record_outcome(ctx, rule, (improved, gap_closed_frac), rule_spent);

        Ok(improved)
    }

    fn dispatch_rule(
        &self,
        ctx: &StageCtx<'_>,
        call: RuleCall,
        live_lp: Option<&mut session::LpSession>,
        clock: &mut clock::DetClock,
    ) -> Result<(heur::HeurExecResult, u64, u64), heur::HeurError> {
        let heur_policy = if call.rule.lns_class() == heur::LnsClass::Lns {
            adapter::context::cap_submip_policy(self.heur_policy, call.budget.sub_ticks())
        } else {
            self.heur_policy
        };
        let completes_inline = matches!(
            call.rule,
            heur::RuleFamily::FeasibilityPump | heur::RuleFamily::FeasibilityJump
        );
        let incumbent_state = if self.knows_incumbent(ctx.req) {
            regime::IncumbentState::Present
        } else {
            regime::IncumbentState::Absent
        };

        suite_dispatch::dispatch_rule_in_frame(
            suite_dispatch::RuleDispatchSpec {
                rule: call.rule,
                budget: call.budget,
                heur_policy: &heur_policy,
                lp_policy: self.lp_policy,
                defer_completion: ctx.req.model.has_continuous_columns() && !completes_inline,
                incumbent_state,
                use_live_lp: true,
            },
            ctx.req,
            ctx.st,
            suite_dispatch::DispatchShared {
                live_lp,
                ..self.dispatch_shared(ctx)
            },
            clock,
        )
    }

    /// What a rule of the stage reads from this suite, without a live LP.
    pub(super) fn dispatch_shared<'a>(
        &'a self,
        ctx: &StageCtx<'a>,
    ) -> suite_dispatch::DispatchShared<'a> {
        suite_dispatch::DispatchShared {
            pool: &self.pool,
            shared_model: self.lp_ctx.shared_model.as_ref(),
            root_prop: self.lp_ctx.root_prop.as_ref(),
            warm_basis: self.lp_ctx.warm_basis.as_ref(),
            lowered: self.lp_ctx.lowered.as_ref(),
            root_point: suite_dispatch::root_point_hint(
                ctx.hints,
                self.lp_ctx.root_point.as_deref(),
            ),
            pseudocosts: ctx.hints.pseudocosts,
            local_boxes: ctx.local_boxes,
            pre_lp_seed: self.lp_ctx.pre_lp_seed.as_deref(),
            live_lp: None,
            root_row_duals: self.lp_ctx.root_row_duals.as_deref(),
            lp_cost_hint_sub_ticks: self.lp_ctx.lp_cost_hint_sub_ticks,
        }
    }

    /// Whether an incumbent from `rule` earns a short CutoffJump polish: in the root or tree while
    /// the gap remains open.
    fn wants_cutoff_polish(
        &self,
        ctx: &StageCtx<'_>,
        rule: heur::RuleFamily,
        clock: &clock::DetClock,
    ) -> bool {
        rule.lns_class() == heur::LnsClass::Standard
            && rule != heur::RuleFamily::CutoffJump
            && self.scheduler.is_rule_enabled(heur::RuleFamily::CutoffJump)
            && matches!(
                ctx.req.stage,
                heur::ExecutionStage::Root | heur::ExecutionStage::Tree
            )
            && !ctx.req.regime.is_gap_closed()
            && !ctx.is_stopped(clock)
    }
}
