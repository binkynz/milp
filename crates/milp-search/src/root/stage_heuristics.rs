//! Stage 4 of Node 0: work-anchored root primal heuristic suite and parallel role dispatch.

use milp_core::{clock, space, util};
use milp_exact::number;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::metrics;
use milp_model::policy;

use super::budgets;
use super::heur_pass;
use super::schedule;
use super::stage_cuts;
use super::stage_heuristics_par;
use crate::{self as search, commit, epoch};

pub(super) enum HeuristicsStageOutcome {
    ContinueToHandoff(Box<stage_cuts::Stage4Entry>),
    EarlyReturn(Box<super::RootStageOutcome>),
}

/// What Stage 4 does after one role or role batch.
pub(super) enum Stage4Step {
    /// Go on with the next role.
    Continue,
    /// Leave the remaining roles out and hand over to the tree.
    EndPhase,
    /// A limit was hit: suspend with the progress so far.
    Stop(clock::StopReason),
    /// Node 0 is settled.
    EarlyReturn(Box<super::RootStageOutcome>),
}

const LOCK_FIXING_RULES: &[heur::RuleFamily] = &[heur::RuleFamily::LockFixing];

/// Marks the closing lock-fixing pass in the role mask, above every
/// [`schedule::Stage4PassKind::mask_bit`].
pub(super) const DEEP_LOCK_FIXING_BIT: u8 = 1 << 7;

pub(super) fn run_stage_heuristics(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    mut entry: stage_cuts::Stage4Entry,
) -> Result<HeuristicsStageOutcome, search::SearchError> {
    entry
        .suite_driver
        .adopt_completion_account(std::mem::take(rmut.resumed_completion));
    entry.suite_driver.scheduler = rmut.heur_scheduler.clone();
    let has_lp = entry.final_primals.is_some();
    let is_minimal_root_init = rctx
        .root_stage_cap_sub
        .is_some_and(|cap| cap <= policy::DetBudget::from_ticks(1).sub_ticks());
    let remaining_root_cap = rctx
        .root_stage_cap_sub
        .map(|cap| cap.saturating_sub(entry.resume.root_heur_spent));

    // Stage 4: Work-anchored Root Primal Heuristic Suite tiered by optimality gap.
    // Always allow Pass 0 when gap > 0 (even below 1%), reserving the < 1% skip for pass_id > 0.
    let has_positive_gap = !rmut.gap_closed(entry.root_lb.as_ref());
    let runs = rctx.mip_policy.heur.enabled.is_on()
        && !(is_minimal_root_init && has_lp && rmut.best_incumbent.is_some())
        && has_positive_gap
        && remaining_root_cap != Some(0);
    let step = if !runs {
        Stage4Step::Continue
    } else if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(rctx.mip_policy, rmut.global_clock, rctx.cancel)
    {
        Stage4Step::Stop(reason)
    } else {
        seed_suite(rctx, rmut, &mut entry);
        let plan = Stage4Plan::price(rctx, rmut, &entry, remaining_root_cap);
        Stage4Run {
            rctx,
            rmut,
            entry: &mut entry,
            plan,
        }
        .run(!is_minimal_root_init)?
    };

    Ok(match step {
        Stage4Step::Continue | Stage4Step::EndPhase => {
            HeuristicsStageOutcome::ContinueToHandoff(Box::new(entry))
        }
        Stage4Step::Stop(reason) => {
            HeuristicsStageOutcome::EarlyReturn(Box::new(suspend_stage4(rctx, rmut, entry, reason)))
        }
        Stage4Step::EarlyReturn(out) => HeuristicsStageOutcome::EarlyReturn(out),
    })
}

/// Hands the suite the root basis, duals, dual bound, and incumbent before its first pass.
fn seed_suite(
    rctx: &super::RootStageCtx<'_>,
    rmut: &super::RootStageMut<'_>,
    entry: &mut stage_cuts::Stage4Entry,
) {
    let problems = &rctx.ctx.problems;
    entry.suite_driver.set_warm_basis(
        entry
            .warm_heur_basis
            .clone()
            .or_else(|| entry.root_basis.clone()),
    );
    entry.suite_driver.set_root_row_duals(
        entry
            .primary_lp_opt
            .as_deref_mut()
            .and_then(|lp| lp.row_duals(&problems.problem)),
    );
    entry.suite_driver.set_dual_bound(
        entry
            .root_lb
            .as_ref()
            .map(number::Rational::to_f64_lossy)
            .filter(|v| v.is_finite()),
    );
    if let Some(ref inc) = *rmut.best_incumbent
        && let Some(crushed) = commit::crush_incumbent_for_pool(rctx.ctx, inc)
    {
        entry
            .suite_driver
            .pool
            .insert(&problems.kernel_model, crushed);
    }
}

/// Checkpoints a stopped Stage 4 with its role progress and LP.
fn suspend_stage4(
    rctx: &super::RootStageCtx<'_>,
    rmut: &super::RootStageMut<'_>,
    mut entry: stage_cuts::Stage4Entry,
    reason: clock::StopReason,
) -> super::RootStageOutcome {
    let rc_table = heur_pass::build_safe_reduced_cost_table(
        rctx.ctx,
        entry.root_rc_raw.as_ref(),
        rmut.fixings,
        &entry.before_lp_fixings,
    );
    let root_lb = entry.root_lb.clone();
    let point = super::types::RootResumePoint::Stage4 {
        before_lp_fixings: entry.before_lp_fixings,
        lowered: entry.lowered,
        final_root_node: Box::new(entry.final_root_node),
        final_primals: entry.final_primals,
        root_basis: entry.root_basis,
        root_lb: entry.root_lb,
        root_rc_raw: entry.root_rc_raw,
        zero_root_flags: entry.zero_root_flags,
        root_heur_spent: entry.resume.root_heur_spent,
        stage4_completed_mask: entry.resume.completed_mask,
        stage_used: entry.resume.stage_used,
        stage4_comp_used: entry.resume.comp_used,
        parallel_pass_done: entry.resume.parallel_done,
        primary_lp: entry.primary_lp_opt,
    };
    let completion = entry.suite_driver.take_completion_account();

    rmut.suspend(reason, root_lb, rc_table, point, completion)
}

/// Prices every Stage 4 role is sized from, fixed before the first one runs.
///
/// Every role is sized from the same phase anchor whether it runs here or on a concurrent worker.
pub(super) struct Stage4Plan {
    pub(super) roles: [schedule::Stage4Role; 7],
    pub(super) root_lp_ref: u64,
    pub(super) remaining_root_cap: Option<u64>,
    pub(super) lns_cap: u64,
    pub(super) lp_comp_cap: u64,
    pub(super) lp_role_setup_sub: u64,
    relaxation: Option<space::Relaxed>,
    pass0_rules: &'static [heur::RuleFamily],
    rounding_price: u64,
    constructive_price: u64,
    sweep_call: u64,
}

impl Stage4Plan {
    fn price(
        rctx: &super::RootStageCtx<'_>,
        rmut: &super::RootStageMut<'_>,
        entry: &stage_cuts::Stage4Entry,
        remaining_root_cap: Option<u64>,
    ) -> Self {
        let mip_policy = rctx.mip_policy;
        let km = &rctx.ctx.problems.kernel_model;
        let weights = mip_policy.execution.family_weights();
        let incumbent = schedule::IncumbentPresence::of(rmut.best_incumbent.as_ref());
        // Pass-0 search shares are bounded by priced sweeps: rounding sweeps once per
        // polarity mode, each constructive rule once, and one sweep call is the least useful
        // share. Completion work comes from the phase pool instead.
        let pass0_rules = schedule::stage4_pass0_rules(incumbent);
        let sweep_call = epoch::TreeRuleCosts::for_model(km, weights).sweep_call_sub_ticks(1);

        Self {
            // Smooth continuous gap-and-ROI-scaled role schedule: the constructive group runs
            // first; without an incumbent, fast primal finders (Jump, DiveFractional, Pump)
            // precede RENS, and with one, RINS/Proximity run early.
            roles: schedule::stage4_role_order(incumbent),
            root_lp_ref: budgets::root_lp_reference_sub(
                rmut.global_metrics,
                km,
                rctx.prior_root_lp_sub_ticks,
            ),
            remaining_root_cap,
            lns_cap: mip_policy.heur.submip.submip_work_cap.sub_ticks(),
            lp_comp_cap: budgets::root_completion_cap_sub(&mip_policy.lp_bridge),
            lp_role_setup_sub: schedule::lp_role_setup_sub_ticks(&weights, km),
            relaxation: entry
                .final_primals
                .as_ref()
                .map(|prims| space::Relaxed::new(prims.clone())),
            pass0_rules,
            rounding_price: budgets::rounding_price_sub(km, weights),
            constructive_price: sweep_call
                .saturating_mul(util::sat_u64(pass0_rules.len().saturating_sub(1))),
            sweep_call,
        }
    }
}

/// Phase budgets one role is granted from, re-derived from the gap before each role.
struct RoleSizing {
    gap_scale: f64,
    budgets: budgets::Stage4Budgets,
    lns_prior: scheduler::LnsCostPrior,
    phase_cap: u64,
    max_comp: u64,
    pass_comp_cap: u64,
}

/// One Stage 4 run over the role order; progress accumulates in `entry.resume`.
struct Stage4Run<'r, 'c, 'm> {
    rctx: &'r super::RootStageCtx<'c>,
    rmut: &'r mut super::RootStageMut<'m>,
    entry: &'r mut stage_cuts::Stage4Entry,
    plan: Stage4Plan,
}

impl Stage4Run<'_, '_, '_> {
    /// Runs every role not completed yet, the constructive group first. `allow_parallel` lets the
    /// rest of the order be dispatched to concurrent workers after it.
    fn run(&mut self, allow_parallel: bool) -> Result<Stage4Step, search::SearchError> {
        for role in self.plan.roles {
            let step = self.run_role(role, allow_parallel)?;
            if !matches!(step, Stage4Step::Continue) {
                return Ok(step);
            }
        }

        self.run_deep_lock_fixing()
    }

    fn run_role(
        &mut self,
        role: schedule::Stage4Role,
        allow_parallel: bool,
    ) -> Result<Stage4Step, search::SearchError> {
        let pass_kind = role.kind;
        if (self.entry.resume.completed_mask & pass_kind.mask_bit()) != 0 {
            return Ok(Stage4Step::Continue);
        }
        if let Some(reason) = self.stop_reason() {
            return Ok(Stage4Step::Stop(reason));
        }
        if !self.rctx.has_frac_lazy
            && let Some(out) = self.close_gap()
        {
            return Ok(Stage4Step::EarlyReturn(Box::new(out)));
        }
        if role.needs_lp && self.plan.relaxation.is_none() {
            return Ok(self.complete(pass_kind));
        }
        let rel_gap = budgets::rel_gap_ratio(
            self.entry.root_lb.as_ref(),
            self.rmut.best_incumbent.as_ref(),
        );
        let is_constructive = pass_kind == schedule::Stage4PassKind::Constructive;
        if !is_constructive && rel_gap.is_some_and(|g| g <= 0.0) {
            return Ok(Stage4Step::EndPhase);
        }
        let sizing = self.size_role(rel_gap);
        if is_constructive {
            self.run_constructive_role(&sizing, allow_parallel)
        } else {
            self.run_search_role(pass_kind, &sizing)
        }
    }

    fn stop_reason(&self) -> Option<clock::StopReason> {
        match search::check_budget(
            self.rctx.mip_policy,
            self.rmut.global_clock,
            self.rctx.cancel,
        ) {
            clock::CheckOutcome::Stop(reason) => Some(reason),
            _ => None,
        }
    }

    fn close_gap(&self) -> Option<super::RootStageOutcome> {
        self.rmut.close_gap(
            self.rctx.ctx,
            self.entry.root_lb.as_ref(),
            self.entry.root_rc_raw.as_ref(),
            &self.entry.before_lp_fixings,
        )
    }

    fn complete(&mut self, pass_kind: schedule::Stage4PassKind) -> Stage4Step {
        self.entry.resume.completed_mask |= pass_kind.mask_bit();
        Stage4Step::Continue
    }

    fn size_role(&mut self, rel_gap: Option<f64>) -> RoleSizing {
        let gap_scale = budgets::smooth_gap_scale_from_ratio(rel_gap);
        let budgets =
            budgets::compute_stage4_budgets(self.plan.root_lp_ref, self.plan.remaining_root_cap);
        self.entry
            .suite_driver
            .set_lp_cost_hint_sub_ticks(budgets.w_ref);
        // Same reference the suite prices its per-rule grants from.
        let lns_prior = scheduler::LnsCostPrior::for_model(
            &self.rctx.mip_policy.execution.family_weights(),
            &self.rctx.ctx.problems.kernel_model,
            self.rmut
                .global_metrics
                .phase_sub_ticks(metrics::Phase::RootLp)
                .max(budgets.w_ref),
        );
        let phase_cap = budgets::effective_stage4_phase_cap(
            &budgets,
            gap_scale,
            self.rmut.best_incumbent.is_some(),
            self.entry.resume.root_heur_spent,
            self.plan.remaining_root_cap,
        );
        // Completion work shares half of the phase, bounded by `lp_comp_cap` so giant root
        // LPs cannot let completion LP solves starve tree search or node-1 dual bounds.
        let max_comp = budgets::stage4_completion_cap_sub(phase_cap, self.plan.lp_comp_cap);

        RoleSizing {
            gap_scale,
            budgets,
            lns_prior,
            phase_cap,
            max_comp,
            pass_comp_cap: max_comp.saturating_sub(self.entry.resume.comp_used),
        }
    }

    fn role_share(&self, kind: schedule::Stage4PassKind, sizing: &RoleSizing) -> u64 {
        schedule::stage4_role_share(schedule::Stage4ShareInput {
            roles: &self.rctx.mip_policy.search.root_roles,
            kind,
            incumbent: schedule::IncumbentPresence::of(self.rmut.best_incumbent.as_ref()),
            phase_cap: sizing.phase_cap,
            w_ref: sizing.budgets.w_ref,
            lns_cap: self.plan.lns_cap,
            setup_sub: self.plan.lp_role_setup_sub,
        })
    }

    /// Runs `rules` under a search share and a completion cap, adding what they spent to the
    /// stage: work beyond `share` counts as completion. Returns the total spent.
    fn run_pass(
        &mut self,
        share: u64,
        comp_cap: u64,
        rules: &[heur::RuleFamily],
    ) -> Result<u64, search::SearchError> {
        let Self {
            rctx,
            rmut,
            entry,
            plan,
        } = self;
        let pass_cap = plan
            .remaining_root_cap
            .map_or(share, |c| share.min(c.max(1)))
            .max(1);
        let search_regime = budgets::root_heur_regime(
            entry.root_lb.as_ref(),
            rmut.best_incumbent.as_ref(),
            rmut.global_metrics,
            rmut.heur_scheduler,
        );
        let (_, spent) = heur_pass::run_root_heur_pass(
            &heur_pass::RootHeurPassContext {
                ctx: rctx.ctx,
                mip_policy: rctx.mip_policy,
                km: &rctx.ctx.problems.kernel_model,
                st: &rctx.ctx.problems.structure,
                relaxation: plan.relaxation.as_ref(),
                exact_held: rctx.exact_held,
                search_regime,
                pass_cap,
                completion_headroom_cap: if plan.remaining_root_cap.is_none() {
                    comp_cap
                } else {
                    0
                },
                selected_rules: rules,
                cancel: rctx.cancel,
            },
            heur_pass::RootIncumbentTargets {
                suite: &mut entry.suite_driver,
                heur_scheduler: rmut.heur_scheduler,
                heur_delta: rmut.heur_delta,
                best: rmut.best_incumbent,
                verified: rmut.verified_incumbents,
                observer: &mut *rmut.observer,
            },
            entry.primary_lp_opt.as_deref_mut(),
            (rmut.global_clock, rmut.global_metrics, rmut.main_clk),
        )?;
        let resume = &mut entry.resume;
        resume.stage_used = resume.stage_used.saturating_add(spent);
        resume.comp_used = resume.comp_used.saturating_add(spent.saturating_sub(share));

        Ok(spent)
    }

    fn run_constructive_role(
        &mut self,
        sizing: &RoleSizing,
        allow_parallel: bool,
    ) -> Result<Stage4Step, search::SearchError> {
        let pass_kind = schedule::Stage4PassKind::Constructive;
        let has_lp = self.plan.relaxation.is_some();
        let sweep_call = self.plan.sweep_call;
        let pass0_min = self
            .plan
            .remaining_root_cap
            .map_or(sweep_call, |c| sweep_call.min(c));
        let pass0_cap = sizing.phase_cap.max(pass0_min);
        let rem_phase0 = pass0_cap.saturating_sub(self.entry.resume.stage_used);
        if rem_phase0 == 0 {
            return Ok(self.complete(pass_kind));
        }
        let pass0_share = self
            .role_share(pass_kind, sizing)
            .max(pass0_min)
            .min(rem_phase0)
            .max(1);
        if has_lp {
            let step = self.run_rounding_then_constructive(sizing, pass0_cap, pass0_share)?;
            if !matches!(step, Stage4Step::Continue) {
                return Ok(step);
            }
        } else {
            self.run_pass(
                pass0_share.min(self.plan.constructive_price).max(1),
                sizing.pass_comp_cap,
                self.plan.pass0_rules.get(1..).unwrap_or(&[]),
            )?;
        }
        self.complete(pass_kind);
        if let Some(reason) = self.stop_reason() {
            return Ok(Stage4Step::Stop(reason));
        }
        let num_workers = usize::from(self.rctx.execution.workers().get()).max(1);
        if num_workers > 1 && allow_parallel && has_lp && !self.entry.resume.parallel_done {
            return stage_heuristics_par::maybe_dispatch_parallel_stage4(
                self.rctx,
                self.rmut,
                self.entry,
                &self.plan,
                sizing.lns_prior,
            );
        }

        Ok(Stage4Step::Continue)
    }

    /// Rounds the root point first, then gives the constructive rules what is left of
    /// `pass0_share` unless rounding settled the root.
    fn run_rounding_then_constructive(
        &mut self,
        sizing: &RoleSizing,
        pass0_cap: u64,
        pass0_share: u64,
    ) -> Result<Stage4Step, search::SearchError> {
        let (rounding, constructive) = self.plan.pass0_rules.split_at(1);
        let rounding_share = self.plan.rounding_price.min(pass0_share).max(1);
        let r_spent = self.run_pass(rounding_share, sizing.pass_comp_cap, rounding)?;
        let r_comp = r_spent.saturating_sub(rounding_share);
        if let Some(out) = self.rmut.certify_unbounded(self.rctx)? {
            return Ok(Stage4Step::EarlyReturn(Box::new(out)));
        }
        if self.rmut.gap_closed(self.entry.root_lb.as_ref()) {
            let settled = if self.rctx.has_frac_lazy {
                None
            } else {
                self.close_gap()
            };
            return Ok(settled.map_or(Stage4Step::EndPhase, |out| {
                Stage4Step::EarlyReturn(Box::new(out))
            }));
        }
        if let Some(reason) = self.stop_reason() {
            self.complete(schedule::Stage4PassKind::Constructive);
            return Ok(Stage4Step::Stop(reason));
        }
        let rem_constructive = pass0_share
            .saturating_sub(r_spent.min(rounding_share))
            .min(self.plan.constructive_price)
            .min(pass0_cap.saturating_sub(self.entry.resume.stage_used));
        if rem_constructive > 0 && !constructive.is_empty() {
            let rem_comp = sizing
                .pass_comp_cap
                .saturating_sub(r_comp)
                .min(sizing.max_comp.saturating_sub(self.entry.resume.comp_used));
            self.run_pass(rem_constructive, rem_comp, constructive)?;
        }

        Ok(Stage4Step::Continue)
    }

    /// Repeats lock fixing once with a model-sized budget when every role left the root without an
    /// incumbent (see [`budgets::deep_lock_fixing_share`]).
    fn run_deep_lock_fixing(&mut self) -> Result<Stage4Step, search::SearchError> {
        if (self.entry.resume.completed_mask & DEEP_LOCK_FIXING_BIT) != 0
            || self.rmut.best_incumbent.is_some()
            || self.plan.relaxation.is_none()
        {
            return Ok(Stage4Step::Continue);
        }
        if let Some(reason) = self.stop_reason() {
            return Ok(Stage4Step::Stop(reason));
        }
        self.entry.resume.completed_mask |= DEEP_LOCK_FIXING_BIT;
        let sizing = self.size_role(None);
        let share = budgets::deep_lock_fixing_share(
            &self.rctx.mip_policy.search.before_lp_gate,
            &self.rctx.ctx.problems.kernel_model,
            sizing.budgets.w_ref,
        );
        if share > 0 {
            self.run_pass(share, sizing.pass_comp_cap, LOCK_FIXING_RULES)?;
        }

        Ok(self
            .stop_reason()
            .map_or(Stage4Step::Continue, Stage4Step::Stop))
    }

    /// Runs one jump, dive, pump, or sub-MIP role within what the phase still affords.
    fn run_search_role(
        &mut self,
        pass_kind: schedule::Stage4PassKind,
        sizing: &RoleSizing,
    ) -> Result<Stage4Step, search::SearchError> {
        let submip = &self.rctx.mip_policy.heur.submip;
        let rem_phase = budgets::stage4_role_phase_cap(
            pass_kind,
            &sizing.budgets,
            sizing.gap_scale,
            self.rmut.best_incumbent.is_some(),
            self.entry.resume.root_heur_spent,
            self.plan.remaining_root_cap,
        )
        .saturating_sub(self.entry.resume.stage_used);
        if rem_phase == 0 {
            return Ok(Stage4Step::Continue);
        }

        let Some(rules) = schedule::stage4_role_rules(
            pass_kind,
            schedule::IncumbentPresence::of(self.rmut.best_incumbent.as_ref()),
            self.entry.suite_driver.pool.entries().len(),
            submip,
        ) else {
            return Ok(self.complete(pass_kind));
        };
        let mut share = self.role_share(pass_kind, sizing).min(rem_phase);
        // A sub-MIP role gets at least one useful call of its cheapest rule, or is skipped.
        if pass_kind.is_lns() {
            let need = schedule::lns_useful_need_sub_ticks(
                self.rmut.heur_scheduler,
                sizing.lns_prior,
                rules,
                submip,
            );
            if need > rem_phase {
                return Ok(self.complete(pass_kind));
            }
            share = share.max(need);
        }
        if share == 0 {
            return Ok(self.complete(pass_kind));
        }
        if self.run_pass(share, sizing.pass_comp_cap, rules)? > 0 {
            self.complete(pass_kind);
        }

        Ok(self
            .stop_reason()
            .map_or(Stage4Step::Continue, Stage4Step::Stop))
    }
}
