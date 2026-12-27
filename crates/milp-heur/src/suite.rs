//! Portfolio orchestration and stage scheduling unifying all 25 primal heuristic
//! rule families across `PreLp`, `Root`, `Tree`, and `Polish` execution phases.
//!
//! Coordinates [`scheduler::HeurScheduler`] (ROI EMA, cost-proportional
//! cooldowns, diving arm selection), ranked [`pool::CandidatePool`], and
//! metered mixed-integer LP completion while preserving exact prefix determinism.
//!
//! # References
//!
//! - Timo Berthold (2006). Primal Heuristics for Mixed Integer Programs.
//!   Diploma thesis, Technische Universitat Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis,
//!   Technische Universitat Berlin.

mod allowance;
mod execute;
mod post_rule;

use std::sync::Arc;

use milp_core::{clock, space};
use milp_model::ablation;
use milp_model::kernel::{metrics, model, regime, structure, trail};
use milp_model::lp_bridge::{basis, direct};
use milp_model::policy;

use crate as heur;
use crate::{adapter, dive, pool, scheduler, sub_presolve, submip, suite_dispatch, verify};

/// Request context supplied to [`HeurSuite::run_stage`].
#[derive(Clone, Copy)]
pub struct SuiteStageRequest<'a> {
    /// Target execution phase (`PreLp`, `Root`, `Tree`, or `Polish`).
    pub stage: heur::ExecutionStage,
    /// Canonical working kernel model.
    pub model: &'a model::Model,
    /// Optional active LP relaxation iterate.
    pub relaxation: Option<&'a space::Relaxed>,
    /// Pre-extracted structural knowledge graph if already cached at root.
    pub structure: Option<&'a structure::Structure>,
    /// Coupled LP/MIP search regime steering gap responsiveness and discovery decay.
    pub regime: regime::SearchRegime,
    /// Cumulative node and LP work metrics.
    pub metrics: &'a metrics::Metrics,
    /// Optional deterministic total budget across the portfolio rules in this stage.
    pub stage_budget_sub_ticks: Option<u64>,
    /// Optional cooperative cancellation signal.
    pub cancel: Option<&'a clock::CancelToken>,
    /// Optional explicit rule subset overriding stage portfolio selection.
    pub selected_rules: Option<&'a [heur::RuleFamily]>,
    /// Active lexicographic objective level slot.
    pub active_slot: usize,
    /// Optional sub-MIP presolver injected by the search layer.
    pub sub_presolver: Option<&'a dyn sub_presolve::SubPresolver>,
    /// Optional sequential inline sub-MIP runner injected by the search layer.
    pub sub_solver: Option<&'a dyn submip::SubSolveRunner>,
}

impl std::fmt::Debug for SuiteStageRequest<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SuiteStageRequest")
            .field("stage", &self.stage)
            .field("active_slot", &self.active_slot)
            .field("stage_budget_sub_ticks", &self.stage_budget_sub_ticks)
            .field("has_sub_presolver", &self.sub_presolver.is_some())
            .field("has_sub_solver", &self.sub_solver.is_some())
            .finish()
    }
}

impl<'a> SuiteStageRequest<'a> {
    /// Overrides the stage heuristic portfolio with an explicit rule slice.
    #[must_use]
    pub const fn with_rules(mut self, rules: &'a [heur::RuleFamily]) -> Self {
        self.selected_rules = Some(rules);

        self
    }

    /// Sets the search regime guiding stage rule selection and budgeting.
    #[must_use]
    pub const fn with_regime(mut self, regime: regime::SearchRegime) -> Self {
        self.regime = regime;
        self
    }

    /// Bounds total work distributed across active portfolio rules in this stage cleanly.
    #[must_use]
    pub const fn with_stage_budget(mut self, sub_ticks: u64) -> Self {
        self.stage_budget_sub_ticks = Some(sub_ticks);
        self
    }

    /// Sets the active lexicographic objective level slot for heuristic guidance and completion.
    #[must_use]
    pub const fn with_active_slot(mut self, active_slot: usize) -> Self {
        self.active_slot = active_slot;
        self
    }

    /// Attaches an optional sub-MIP presolver injected by the search layer.
    #[must_use]
    pub const fn with_sub_presolver(
        mut self,
        sub_presolver: Option<&'a dyn sub_presolve::SubPresolver>,
    ) -> Self {
        self.sub_presolver = sub_presolver;
        self
    }

    /// Attaches an optional sequential inline sub-MIP runner injected by the search layer.
    #[must_use]
    pub const fn with_sub_solver(
        mut self,
        sub_solver: Option<&'a dyn submip::SubSolveRunner>,
    ) -> Self {
        self.sub_solver = sub_solver;
        self
    }
}

/// Sub-tick work attribution summary captured by the most recent [`HeurSuite::run_stage`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageWorkSummary {
    /// Total sub-ticks spent across all rules in the stage.
    pub total_sub_ticks: u64,
    /// Sub-ticks spent in LNS / polishing sub-MIP rules.
    pub sub_mip_sub_ticks: u64,
    /// Sub-ticks spent in LP-backed heuristic rules (pump, diving, LNS sub-MIPs).
    pub heur_lp_sub_ticks: u64,
}

impl StageWorkSummary {
    /// Adds a run that spent `total` sub-ticks, `heur_lp` of them on LPs.
    const fn add(&mut self, total: u64, heur_lp: u64) {
        self.total_sub_ticks = self.total_sub_ticks.saturating_add(total);
        self.heur_lp_sub_ticks = self.heur_lp_sub_ticks.saturating_add(heur_lp);
    }

    const fn add_sub_mip(&mut self, sub_ticks: u64) {
        self.sub_mip_sub_ticks = self.sub_mip_sub_ticks.saturating_add(sub_ticks);
    }
}

/// Stateful heuristic portfolio orchestrator combining the unified
/// [`scheduler::HeurScheduler`] and ranked [`pool::CandidatePool`].
#[derive(Clone, Debug)]
pub struct HeurSuite {
    /// Unified ROI scheduler, diving arm selector, and cooldown state.
    pub scheduler: scheduler::HeurScheduler,
    /// Deterministic ranked incumbent pool feeding LNS and polish heuristics.
    pub pool: pool::CandidatePool,
    /// Validated heuristic suite configuration.
    pub heur_policy: policy::HeurPolicy,
    /// Validated LP bridge policy for simplex dives and completions.
    pub lp_policy: policy::LpBridgePolicy,
    lp_ctx: suite_dispatch::HeurLpContext,
    last_stage_work: StageWorkSummary,
    last_delta: scheduler::SchedulerDelta,
}

impl HeurSuite {
    /// Constructs a heuristic portfolio suite backed by `heur_policy` and `lp_policy`.
    #[must_use]
    pub fn new(heur_policy: policy::HeurPolicy, lp_policy: policy::LpBridgePolicy) -> Self {
        let scheduler = scheduler::HeurScheduler::from_heur_policy(&heur_policy);
        Self {
            scheduler,
            pool: pool::CandidatePool::new(8),
            heur_policy,
            lp_policy,
            lp_ctx: suite_dispatch::HeurLpContext::default(),
            last_stage_work: StageWorkSummary::default(),
            last_delta: scheduler::SchedulerDelta::new(),
        }
    }

    /// Constructs a heap-boxed heuristic portfolio suite to keep large search frames small.
    #[must_use]
    pub fn new_boxed(
        heur_policy: policy::HeurPolicy,
        lp_policy: policy::LpBridgePolicy,
    ) -> Box<Self> {
        Box::new(Self::new(heur_policy, lp_policy))
    }

    /// Returns the work breakdown recorded by the most recent [`HeurSuite::run_stage`] call.
    #[must_use]
    pub const fn last_stage_work(&self) -> StageWorkSummary {
        self.last_stage_work
    }

    /// Borrows the active per-component ablation overrides enforced by this suite.
    #[must_use]
    pub const fn ablation_overrides(&self) -> &ablation::AblationOverrides {
        self.scheduler.ablation_overrides()
    }

    /// Sets per-component ablation overrides controlling rule enabling and effort scaling.
    pub fn set_ablation_overrides(&mut self, overrides: ablation::AblationOverrides) {
        self.scheduler.set_ablation_overrides(overrides);
    }

    /// Takes the sequential-equivalent scheduler delta emitted by the most recent stage call.
    pub fn take_last_delta(&mut self) -> scheduler::SchedulerDelta {
        self.last_delta.take()
    }

    /// Borrows the scheduler delta emitted by the most recent stage call.
    #[must_use]
    pub const fn last_delta(&self) -> &scheduler::SchedulerDelta {
        &self.last_delta
    }

    /// Attaches an optional finite dual objective bound used for relative gap checks.
    pub fn set_dual_bound(&mut self, dual_bound: Option<f64>) {
        self.lp_ctx.dual_bound = dual_bound.filter(|v| v.is_finite());
    }

    /// Attaches an optional pre-cut warm LP basis used to initialize simplex dives and pumps.
    pub fn set_warm_basis(&mut self, warm_basis: Option<basis::BasisState>) {
        self.lp_ctx.warm_basis = warm_basis;
    }

    /// Attaches an optional pre-lowered LP model shared across LP-backed heuristics.
    pub fn set_lowered_model(&mut self, lowered: Option<Arc<direct::LoweredModel>>) {
        self.lp_ctx.lowered = lowered;
    }

    /// Attaches an optional shared `Arc<model::Model>` reused by LP dives without cloning.
    pub fn set_shared_model(&mut self, model: Option<Arc<model::Model>>) {
        let keep_root_prop = matches!(
            (&self.lp_ctx.root_prop, &model),
            (Some(rp), Some(m)) if rp.matches_model(m)
        );
        if !keep_root_prop {
            self.lp_ctx.root_prop = None;
        }
        self.lp_ctx.shared_model = model;
    }

    /// Attaches an optional settled root propagation snapshot shared across heuristic rules.
    pub fn set_root_propagation(&mut self, root_prop: Option<Arc<heur::RootPropagationSnapshot>>) {
        self.lp_ctx.root_prop = root_prop;
    }

    /// Returns a cloned handle to the attached settled root propagation snapshot, if any.
    #[must_use]
    pub fn root_propagation(&self) -> Option<Arc<heur::RootPropagationSnapshot>> {
        self.lp_ctx.root_prop.clone()
    }

    /// Stores a pre-LP primal seed assignment consumed by subsequent root rules.
    pub fn set_pre_lp_seed(&mut self, seed: Option<Vec<i64>>) {
        self.lp_ctx.pre_lp_seed = seed;
    }

    /// Takes and clears the stored pre-LP primal seed assignment.
    pub fn take_pre_lp_seed(&mut self) -> Option<Vec<i64>> {
        self.lp_ctx.pre_lp_seed.take()
    }

    /// Attaches an optional root LP primal vector used to orient `DiveArm::Linesearch`.
    pub fn set_root_point(&mut self, root_point: Option<Vec<f64>>) {
        self.lp_ctx.root_point = root_point;
    }

    /// Attaches optional root LP linear-row dual multipliers used to guide `SetCover`.
    pub fn set_root_row_duals(&mut self, duals: Option<Vec<f64>>) {
        self.lp_ctx.root_row_duals = duals;
    }

    /// Attaches an optional reference LP solve cost in sub-ticks for scaling heuristic LP caps.
    pub fn set_lp_cost_hint_sub_ticks(&mut self, lp_cost_sub_ticks: u64) {
        self.lp_ctx.lp_cost_hint_sub_ticks = (lp_cost_sub_ticks > 0).then_some(lp_cost_sub_ticks);
    }

    /// Work for the next fresh completion attempt.
    pub fn completion_attempt_cap_sub(&self, km: &model::Model, metrics: &metrics::Metrics) -> u64 {
        let seed = adapter::sibling_completion_cap_for_policy(
            km,
            metrics,
            &self.lp_policy,
            self.lp_ctx.lp_cost_hint_sub_ticks,
        );

        self.lp_ctx.completion.grant_sub_ticks(seed, 0)
    }

    /// Hands out the completion account (its measured cost and parked attempt).
    pub fn take_completion_account(&mut self) -> verify::CompletionAccount {
        std::mem::take(&mut self.lp_ctx.completion)
    }

    /// Adopts a completion account handed out by another suite of the same model.
    pub fn adopt_completion_account(&mut self, account: verify::CompletionAccount) {
        self.lp_ctx.completion.adopt(account);
    }

    /// Notifies the scheduler of a global dual-bound improvement, halving consecutive miss counts
    /// for standard rules while uniformly skipping all LNS rules when configured.
    pub fn notify_dual_bound_improved(&mut self) {
        self.scheduler
            .notify_dual_bound_improved(&self.heur_policy.submip);
    }

    /// Executes the deterministic heuristic portfolio appropriate for `req.stage`,
    /// returning every newly discovered verified incumbent added to `self.pool`.
    pub fn run_stage(
        &mut self,
        req: SuiteStageRequest<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Vec<heur::PrimalCandidate>, heur::HeurError> {
        self.run_stage_with_hints(req, dive::DiveHints::default(), clock)
    }

    /// Executes [`HeurSuite::run_stage`] while forwarding optional [`dive::DiveHints`]
    /// (`root_point` and [`milp_model::kernel::pseudocost::PseudocostView`]) to LP diving rules.
    pub fn run_stage_with_hints(
        &mut self,
        req: SuiteStageRequest<'_>,
        hints: dive::DiveHints<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Vec<heur::PrimalCandidate>, heur::HeurError> {
        self.run_stage_with_node_context(req, hints, None, clock)
    }

    /// Reorders the LNS rules of `rules` by value per useful-call work; other rules keep
    /// their positions.
    fn rank_root_lns_rules(&self, rules: &mut [heur::RuleFamily], prior: scheduler::LnsCostPrior) {
        let is_lns = |r: &heur::RuleFamily| r.lns_class() == heur::LnsClass::Lns;
        let mut lns: Vec<heur::RuleFamily> = rules.iter().copied().filter(is_lns).collect();
        if lns.len() < 2 {
            return;
        }
        self.scheduler.rank_lns_rules(&mut lns, prior);
        for (slot, rule) in rules.iter_mut().filter(|r| is_lns(r)).zip(lns) {
            *slot = rule;
        }
    }

    pub(crate) fn run_stage_with_node_context(
        &mut self,
        req: SuiteStageRequest<'_>,
        hints: dive::DiveHints<'_>,
        local_boxes: Option<&[trail::ColBox]>,
        clock: &mut clock::DetClock,
    ) -> Result<Vec<heur::PrimalCandidate>, heur::HeurError> {
        self.run_rules_with_live_lp(req, hints, local_boxes, None, clock)
    }
}

#[cfg(test)]
mod tests;
