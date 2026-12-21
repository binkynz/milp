//! Stage execution loop coordinating rule budgeting, dispatch, completion, and deltas.

use milp_core::clock;
use milp_model::kernel::{metrics, regime, structure, trail};
use milp_model::lp_bridge::session;
use milp_model::policy;

use super::post_rule;
use crate as heur;
use crate::{adapter, dive, scheduler, suite_dispatch, verify};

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
        if let Some(root_pt) = hints.root_point {
            // The slice compare touches up to every entry; a refresh copies them all.
            let mut touched = root_pt.len();
            if self.lp_ctx.root_point.as_deref() != Some(root_pt) {
                self.lp_ctx.root_point = Some(root_pt.to_vec());
                touched = touched.saturating_add(root_pt.len());
            }
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(touched.max(1)).unwrap_or(u64::MAX),
            );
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
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(cached.len().max(1)).unwrap_or(u64::MAX),
            );
            self.lp_ctx.root_point = Some(cached);
        }
        self.last_stage_work = super::StageWorkSummary::default();
        self.last_delta = scheduler::SchedulerDelta::new();
        if self.heur_policy.enabled == policy::Switch::Off
            || clock.is_frame_expired()
            || clock::CancelToken::any_cancelled(req.cancel)
        {
            return Ok(Vec::new());
        }

        let has_local_inc = self.pool.best().is_some();
        let has_incumbent = has_local_inc
            || (req.stage == heur::ExecutionStage::Tree
                && req.regime.incumbent_state().is_present());

        let node_lp_sub = req.metrics.phase_sub_ticks(metrics::Phase::NodeLp);
        let root_lp_sub = req.metrics.phase_sub_ticks(metrics::Phase::RootLp);
        let eff_root_lp_sub = self
            .lp_ctx
            .lp_cost_hint_sub_ticks
            .map_or(root_lp_sub, |h| root_lp_sub.max(h));
        let lns_prior =
            scheduler::LnsCostPrior::for_model(&clock.weights(), req.model, eff_root_lp_sub);
        let lns_prior = if req.stage == heur::ExecutionStage::Tree {
            scheduler::LnsCostPrior::for_tree(
                lns_prior.setup_sub_ticks,
                req.model.total_nnz(),
                req.metrics,
            )
        } else {
            lns_prior
        };
        let mut rules = match req.selected_rules {
            Some(explicit) => explicit.to_vec(),
            None => suite_dispatch::select_rules_for_stage(
                &self.scheduler,
                &self.pool,
                &self.heur_policy,
                suite_dispatch::StageSelectionInput {
                    stage: req.stage,
                    has_incumbent,
                    has_local_inc,
                    regime: req.regime,
                    has_lp: req.relaxation.is_some(),
                    node_lp_sub,
                    root_lp_sub,
                    lns_prior,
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
            self.rank_root_lns_rules(&mut rules, lns_prior);
        }
        let owned_st;
        let st = match req.structure {
            Some(existing) => existing,
            None => {
                owned_st = structure::Structure::extract_from_model(req.model, clock);
                if clock.is_frame_expired() {
                    return Ok(Vec::new());
                }
                &owned_st
            }
        };

        let mut stage_delta = scheduler::SchedulerDelta::new();
        let mut discovered = Vec::new();
        let total_rules = rules.len();
        let mut search_spent: u64 = 0;
        let mut comp_spent_total: u64 = 0;
        let mut ran_post_inc_cutoff = false;
        let model_has_cont = req.model.has_continuous_columns();
        // Every rule of the stage earns one completion attempt; unused attempts flow forward.
        let comp_seed = if model_has_cont {
            adapter::sibling_completion_cap_for_policy(
                req.model,
                req.metrics,
                &self.lp_policy,
                self.lp_ctx.lp_cost_hint_sub_ticks,
            )
        } else {
            0
        };
        // An attempt is granted its share of the completion plus its own priced overhead.
        let attempt_cap = |completion: &verify::CompletionAccount,
                           warm: Option<&verify::CompletionBasis>,
                           invested: u64| {
            completion
                .grant_sub_ticks(comp_seed, invested)
                .saturating_add(verify::completion_stage::completion_overhead_sub_ticks(
                    req.model,
                    live_lp.as_deref(),
                    warm,
                    clock.weights(),
                ))
        };
        let attempt_comp_cap = if model_has_cont {
            attempt_cap(&self.lp_ctx.completion, None, 0)
        } else {
            0
        };
        // A parked attempt is owed its own grant on top of the fresh attempts.
        let resume_extra = self
            .lp_ctx
            .completion
            .resumable(live_lp.is_some())
            .filter(|_| model_has_cont)
            .map_or(0, |p| {
                attempt_cap(
                    &self.lp_ctx.completion,
                    Some(&p.basis),
                    p.invested_sub_ticks,
                )
                .saturating_sub(attempt_comp_cap)
            });
        let stage_comp_cap = attempt_comp_cap
            .saturating_mul(u64::try_from(total_rules.max(1)).unwrap_or(u64::MAX))
            .saturating_add(resume_extra);

        let nnz = req.model.total_nnz().max(1);
        let nnz_u64 = u64::try_from(nnz).unwrap_or(u64::MAX);
        for (idx, rule) in rules.into_iter().enumerate() {
            if clock.is_frame_expired() || clock::CancelToken::any_cancelled(req.cancel) {
                break;
            }
            if req.regime.is_gap_closed() && req.stage != heur::ExecutionStage::Polish {
                break;
            }
            let is_lns_rule = rule.lns_class() == heur::LnsClass::Lns;
            let tree_lp_sub =
                scheduler::tree_lp_axis_sub_ticks(is_lns_rule, node_lp_sub, root_lp_sub);
            let lns_useful = if is_lns_rule {
                self.scheduler.lns_useful_cost_sub_ticks(rule, lns_prior)
            } else {
                0
            };
            let rem_stage_budget = req
                .stage_budget_sub_ticks
                .map(|cap| cap.saturating_sub(search_spent));
            let root_size_cap = if req.stage == heur::ExecutionStage::Root {
                let nnz_sub = nnz_u64.saturating_mul(8_192).max(524_288);
                Some(
                    eff_root_lp_sub
                        .saturating_mul(2)
                        .max(nnz_sub.saturating_mul(2)),
                )
            } else {
                None
            };
            // One useful call within the per-call cap (`0` when disabled or zero-capped).
            let capped_need = scheduler::capped_lns_useful(lns_useful, &self.heur_policy.submip);
            if is_lns_rule && capped_need == 0 {
                continue;
            }
            // Scale root LNS sub-MIP calls continuously from RootLp and one useful call.
            let root_lns_cap = if req.stage == heur::ExecutionStage::Root && is_lns_rule {
                adapter::context::root_lns_cap_sub_ticks(eff_root_lp_sub, capped_need)
            } else {
                None
            };
            let allowance = if let Some(rem_stage) = rem_stage_budget {
                if rem_stage == 0 {
                    break;
                }
                let rules_left = u64::try_from(total_rules.saturating_sub(idx))
                    .unwrap_or(1)
                    .max(1);
                let elastic_cap = if rules_left <= 1 {
                    rem_stage
                } else {
                    rem_stage
                        .saturating_mul(2)
                        .checked_div(rules_left.saturating_add(1))
                        .unwrap_or(1)
                        .max(1)
                        .min(rem_stage)
                };
                let bounded_elastic = root_lns_cap.map_or(elastic_cap, |cap| elastic_cap.min(cap));
                let effective = if req.stage == heur::ExecutionStage::Tree && is_lns_rule {
                    bounded_elastic.max(capped_need).min(rem_stage)
                } else if req.stage == heur::ExecutionStage::Root && is_lns_rule {
                    if capped_need > rem_stage {
                        continue;
                    }
                    bounded_elastic.max(capped_need)
                } else {
                    bounded_elastic
                };
                policy::DetBudget::from_sub_ticks(effective)
            } else {
                let acc = if req.stage == heur::ExecutionStage::Tree
                    && matches!(rule, heur::RuleFamily::Dive(_))
                {
                    self.scheduler.dive_family_account()
                } else {
                    self.scheduler.account(rule)
                };
                let max_shift = if is_lns_rule {
                    self.scheduler.config().adaptation.max_lns_backoff_shift
                } else {
                    self.scheduler.config().adaptation.max_miss_backoff_shift
                };
                let shift = acc.consecutive_misses.min(max_shift);
                let wu = clock::DetClock::work_units_to_sub_ticks;
                let base_budget = match req.stage {
                    heur::ExecutionStage::PreLp => wu(8_192).max(nnz_u64.saturating_mul(wu(128))),
                    heur::ExecutionStage::Root | heur::ExecutionStage::Polish => {
                        let raw = eff_root_lp_sub.max(wu(65_536)).max(capped_need);
                        root_lns_cap.or(root_size_cap).map_or(raw, |sc| raw.min(sc))
                    }
                    heur::ExecutionStage::Tree => {
                        if is_lns_rule {
                            capped_need.max(node_lp_sub / 8)
                        } else {
                            eff_root_lp_sub.max(node_lp_sub / 8).max(wu(16_384))
                        }
                    }
                };
                let shifted = (base_budget >> shift).max(u64::from(acc.calls == 0));
                let final_budget = if is_lns_rule {
                    let submip_cap = self.heur_policy.submip.submip_work_cap.sub_ticks();
                    let capped = if submip_cap > 0 {
                        shifted.min(submip_cap)
                    } else {
                        shifted
                    };
                    if req.stage == heur::ExecutionStage::Tree && capped > 0 {
                        capped.max(capped_need)
                    } else {
                        capped
                    }
                } else {
                    shifted
                };
                policy::DetBudget::from_sub_ticks(final_budget)
            };
            let allowance = policy::DetBudget::from_sub_ticks(
                self.scheduler
                    .scale_rule_budget(rule, allowance.sub_ticks()),
            );
            if allowance.sub_ticks() == 0 {
                continue;
            }

            let cur_incumbent_state = if self.pool.best().is_some()
                || (req.stage == heur::ExecutionStage::Tree
                    && req.regime.incumbent_state().is_present())
            {
                regime::IncumbentState::Present
            } else {
                regime::IncumbentState::Absent
            };
            let rule_heur_policy = if rule.lns_class() == heur::LnsClass::Lns {
                adapter::context::cap_submip_policy(self.heur_policy, allowance.sub_ticks())
            } else {
                self.heur_policy
            };
            let rule_defer_completion = model_has_cont
                && !matches!(
                    rule,
                    heur::RuleFamily::FeasibilityPump | heur::RuleFamily::FeasibilityJump
                );
            let (run_res, spent, rule_lp_sub) = suite_dispatch::dispatch_rule_in_frame(
                suite_dispatch::RuleDispatchSpec {
                    rule,
                    budget: allowance,
                    heur_policy: &rule_heur_policy,
                    lp_policy: self.lp_policy,
                    defer_completion: rule_defer_completion,
                    incumbent_state: cur_incumbent_state,
                    use_live_lp: true,
                },
                &req,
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
                    live_lp: live_lp.as_deref_mut(),
                    root_row_duals: self.lp_ctx.root_row_duals.as_deref(),
                    lp_cost_hint_sub_ticks: self.lp_ctx.lp_cost_hint_sub_ticks,
                },
                clock,
            )?;
            stage_delta.record_submip_reach(rule, spent, run_res.submip_reach);
            search_spent = search_spent.saturating_add(spent);
            self.last_stage_work.total_sub_ticks =
                self.last_stage_work.total_sub_ticks.saturating_add(spent);
            self.last_stage_work.heur_lp_sub_ticks = self
                .last_stage_work
                .heur_lp_sub_ticks
                .saturating_add(rule_lp_sub);

            let is_sub_mip = rule.lns_class() == heur::LnsClass::Lns;
            if is_sub_mip {
                self.last_stage_work.sub_mip_sub_ticks =
                    self.last_stage_work.sub_mip_sub_ticks.saturating_add(spent);
            }

            let mut cand = match run_res.outcome {
                heur::HeurOutcome::Candidate(c) => Some(c),
                heur::HeurOutcome::Multiple(mut list) => list.pop(),
                heur::HeurOutcome::NoCandidate => None,
            };
            let mut skeletons = run_res.skeletons;
            let mut rule_spent_total = spent;

            // Decoupled sibling ClockFrame for mixed-integer continuous LP completion; an
            // attempt interrupted on its budget resumes first from the basis it reached.
            if cand.is_none()
                && let Some(comp_out) = self.resolve_deferred_completions(
                    &req,
                    live_lp.as_deref_mut(),
                    &mut skeletons,
                    &post_rule::CompletionPassCfg {
                        total_rules,
                        idx,
                        rule,
                        comp_seed,
                        attempt_comp_cap,
                        stage_comp_cap,
                        had_incumbent: has_incumbent || !discovered.is_empty(),
                        search_spent,
                        lock_fixing_partial: run_res.lock_fixing_partial.as_ref(),
                    },
                    &mut comp_spent_total,
                    clock,
                )?
            {
                rule_spent_total = rule_spent_total.saturating_add(comp_out.comp_spent);
                self.last_stage_work.total_sub_ticks = self
                    .last_stage_work
                    .total_sub_ticks
                    .saturating_add(comp_out.comp_spent);
                self.last_stage_work.heur_lp_sub_ticks = self
                    .last_stage_work
                    .heur_lp_sub_ticks
                    .saturating_add(comp_out.comp_lp_sub);
                cand = comp_out.candidate;
            }

            // Independent sibling SubMip fixing pass when LockFixing fixes >= 50% of free integers.
            let mut lock_partial_fixing = run_res.lock_fixing_partial;
            if let Some(ref mut pf) = lock_partial_fixing
                && let Some(seed) = pf.seed.take()
            {
                self.lp_ctx.pre_lp_seed = Some(seed);
            }
            if cand.is_none()
                && let Some(sub_cand) = self.maybe_run_lock_fixing_submip(
                    &req,
                    rule,
                    lock_partial_fixing,
                    &mut search_spent,
                    &mut rule_spent_total,
                    clock,
                )?
            {
                cand = Some(sub_cand);
            }

            let prev_best_obj = self.pool.best().map(|e| e.candidate.objective.clone());
            let mut improved_best = false;
            let mut gap_closed_frac = 0.0_f64;
            let outcome = if let Some(c) = cand {
                let inserted = self.pool.insert(req.model, c.clone());
                if inserted {
                    improved_best = prev_best_obj
                        .as_ref()
                        .is_none_or(|prev| c.objective < *prev);
                    discovered.push(c.clone());
                    if improved_best {
                        gap_closed_frac = scheduler::compute_improvement_frac_and_ppm(
                            prev_best_obj.as_ref(),
                            &c.objective,
                            self.lp_ctx.dual_bound,
                        )
                        .0;
                        scheduler::IncumbentOutcome::FoundIncumbent
                    } else {
                        scheduler::IncumbentOutcome::NoImprovement
                    }
                } else {
                    scheduler::IncumbentOutcome::NoImprovement
                }
            } else {
                scheduler::IncumbentOutcome::NoImprovement
            };

            stage_delta.record_rule_outcome(
                req.stage,
                Some(rule),
                outcome,
                gap_closed_frac,
                rule_spent_total,
                tree_lp_sub,
            );
            if req.stage == heur::ExecutionStage::Tree {
                stage_delta.record_tree_work(rule_spent_total);
            }

            if req.stage == heur::ExecutionStage::PreLp && !discovered.is_empty() {
                break;
            }

            // Short post-incumbent CutoffJump polish in Root/Tree while gap remains open.
            if improved_best
                && !ran_post_inc_cutoff
                && rule.lns_class() == heur::LnsClass::Standard
                && rule != heur::RuleFamily::CutoffJump
                && self.scheduler.is_rule_enabled(heur::RuleFamily::CutoffJump)
                && matches!(
                    req.stage,
                    heur::ExecutionStage::Root | heur::ExecutionStage::Tree
                )
                && !req.regime.is_gap_closed()
                && !clock.is_frame_expired()
                && !clock::CancelToken::any_cancelled(req.cancel)
            {
                ran_post_inc_cutoff = true;
                self.maybe_run_post_inc_cutoff_jump(
                    &post_rule::CutoffJumpCtx {
                        req: &req,
                        st,
                        hints,
                        local_boxes,
                        nnz,
                    },
                    &mut search_spent,
                    &mut stage_delta,
                    &mut discovered,
                    clock,
                )?;
            }
        }

        self.scheduler.merge_delta(&stage_delta);
        self.last_delta = stage_delta;

        Ok(discovered)
    }
}
