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

use std::sync::Arc;

use milp_core::{clock, space};
use milp_model::kernel::{metrics, model, regime, structure, trail};
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;

use crate::heur;
use crate::heur::{adapter, dive, pool, scheduler, sub_presolve, suite_pre_lp, verify};

pub use super::adapter::RuleAdapter;

struct StageSelectionInput {
    stage: heur::ExecutionStage,
    has_incumbent: bool,
    has_local_inc: bool,
    regime: regime::SearchRegime,
    has_lp: bool,
    node_lp_sub: u64,
    root_lp_sub: u64,
    lns_prior: scheduler::LnsCostPrior,
    nnz: usize,
}

struct SuiteTreeCostModel<'a> {
    std_cost: u64,
    lns_prior: scheduler::LnsCostPrior,
    scheduler: &'a scheduler::HeurScheduler,
    submip: &'a policy::SubMipPolicy,
}

impl scheduler::TreeCostModel for SuiteTreeCostModel<'_> {
    fn min_useful_sub_ticks(&self, _rule: heur::RuleFamily) -> u64 {
        self.std_cost
    }

    fn lns_need_sub_ticks(&self, rule: heur::RuleFamily) -> u64 {
        scheduler::capped_lns_useful(
            self.scheduler
                .lns_useful_cost_sub_ticks(rule, self.lns_prior),
            self.submip,
        )
    }
}

fn scale_sub_ticks(sub_ticks: u64, factor: f64) -> u64 {
    if sub_ticks == 0 || !factor.is_finite() || factor <= 0.0 {
        return 0;
    }
    ((sub_ticks as f64) * factor)
        .round()
        .clamp(0.0, u64::MAX as f64) as u64
}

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
}

impl std::fmt::Debug for SuiteStageRequest<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SuiteStageRequest")
            .field("stage", &self.stage)
            .field("active_slot", &self.active_slot)
            .field("stage_budget_sub_ticks", &self.stage_budget_sub_ticks)
            .field("has_sub_presolver", &self.sub_presolver.is_some())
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
    warm_basis: Option<basis::BasisState>,
    lowered: Option<Arc<direct::LoweredModel>>,
    shared_model: Option<Arc<model::Model>>,
    root_point: Option<Vec<f64>>,
    pre_lp_seed: Option<Vec<i64>>,
    root_row_duals: Option<Vec<f64>>,
    lp_cost_hint_sub_ticks: Option<u64>,
    last_stage_work: StageWorkSummary,
    last_delta: scheduler::SchedulerDelta,
    dual_bound: Option<f64>,
    completion: verify::CompletionAccount,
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
            warm_basis: None,
            lowered: None,
            shared_model: None,
            root_point: None,
            pre_lp_seed: None,
            root_row_duals: None,
            lp_cost_hint_sub_ticks: None,
            last_stage_work: StageWorkSummary::default(),
            last_delta: scheduler::SchedulerDelta::new(),
            dual_bound: None,
            completion: verify::CompletionAccount::default(),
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
        self.dual_bound = dual_bound.filter(|v| v.is_finite());
    }

    /// Attaches an optional pre-cut warm LP basis used to initialize simplex dives and pumps.
    pub fn set_warm_basis(&mut self, warm_basis: Option<basis::BasisState>) {
        self.warm_basis = warm_basis;
    }

    /// Attaches an optional pre-lowered LP model shared across LP-backed heuristics.
    pub fn set_lowered_model(&mut self, lowered: Option<Arc<direct::LoweredModel>>) {
        self.lowered = lowered;
    }

    /// Attaches an optional shared `Arc<model::Model>` reused by LP dives without cloning.
    pub fn set_shared_model(&mut self, model: Option<Arc<model::Model>>) {
        self.shared_model = model;
    }

    /// Stores a pre-LP primal seed assignment consumed by subsequent root rules.
    pub fn set_pre_lp_seed(&mut self, seed: Option<Vec<i64>>) {
        self.pre_lp_seed = seed;
    }

    /// Takes and clears the stored pre-LP primal seed assignment.
    pub fn take_pre_lp_seed(&mut self) -> Option<Vec<i64>> {
        self.pre_lp_seed.take()
    }

    /// Attaches an optional root LP primal vector used to orient `DiveArm::Linesearch`.
    pub fn set_root_point(&mut self, root_point: Option<Vec<f64>>) {
        self.root_point = root_point;
    }

    /// Attaches optional root LP linear-row dual multipliers used to guide `SetCover`.
    pub fn set_root_row_duals(&mut self, duals: Option<Vec<f64>>) {
        self.root_row_duals = duals;
    }

    /// Attaches an optional reference LP solve cost in sub-ticks for scaling heuristic LP caps.
    pub fn set_lp_cost_hint_sub_ticks(&mut self, lp_cost_sub_ticks: u64) {
        self.lp_cost_hint_sub_ticks = (lp_cost_sub_ticks > 0).then_some(lp_cost_sub_ticks);
    }

    /// Work for the next fresh completion attempt.
    pub fn completion_attempt_cap_sub(&self, km: &model::Model, metrics: &metrics::Metrics) -> u64 {
        let seed = adapter::sibling_completion_cap_for_policy(
            km,
            metrics,
            &self.lp_policy,
            self.lp_cost_hint_sub_ticks,
        );

        self.completion.grant_sub_ticks(seed, 0)
    }

    /// Hands out the completion account (its measured cost and parked attempt).
    pub fn take_completion_account(&mut self) -> verify::CompletionAccount {
        std::mem::take(&mut self.completion)
    }

    /// Adopts a completion account handed out by another suite of the same model.
    pub fn adopt_completion_account(&mut self, account: verify::CompletionAccount) {
        self.completion.adopt(account);
    }

    /// Minimum useful budget for a pre-LP partial-fixing sub-MIP on `km` (scaled from setup cost).
    fn lock_fixing_submip_min_sub(km: &model::Model) -> u64 {
        scheduler::LnsCostPrior::for_model(&clock::FamilyWeights::default(), km, 0)
            .setup_sub_ticks
            .saturating_mul(2)
            .max(clock::DetClock::work_units_to_sub_ticks(4_096))
    }

    /// Budget of the pre-LP partial-fixing sub-MIP that follows a lock-fixing rule fixing at
    /// least half of its free integers, or `None` when that sub-MIP does not run.
    fn lock_fixing_submip_budget(
        &self,
        req: &SuiteStageRequest<'_>,
        rule: heur::RuleFamily,
        partial: Option<&adapter::LockFixingPartialFixing>,
        search_spent: u64,
    ) -> Option<u64> {
        let pf = partial?;
        if req.stage != heur::ExecutionStage::PreLp
            || rule != heur::RuleFamily::LockFixing
            || pf.free_integers == 0
            || pf.fixed.is_empty()
            || pf.fixed.len().saturating_mul(2) < pf.free_integers
            || self.heur_policy.submip.enabled != policy::Switch::On
        {
            return None;
        }
        let raw = adapter::pre_lp_fixing_submip_cap_sub(req.model, &self.heur_policy.submip);
        let avail = req
            .stage_budget_sub_ticks
            .map_or(raw, |cap| raw.min(cap.saturating_sub(search_spent)));
        let gate = Self::lock_fixing_submip_min_sub(req.model);

        (avail >= gate).then_some(avail)
    }

    /// Notifies the scheduler of a global dual-bound improvement, halving standard miss backoff
    /// while uniformly skipping all LNS rules when configured.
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

    /// Runs the scheduled heuristic rules for one stage using an optional live LP session.
    pub fn run_rules_with_live_lp(
        &mut self,
        req: SuiteStageRequest<'_>,
        hints: dive::DiveHints<'_>,
        local_boxes: Option<&[trail::ColBox]>,
        mut live_lp: Option<&mut session::LpSession>,
        clock: &mut clock::DetClock,
    ) -> Result<Vec<heur::PrimalCandidate>, heur::HeurError> {
        if let Some(root_pt) = hints.root_point {
            // The slice compare touches up to every entry; a refresh copies them all.
            let mut touched = root_pt.len();
            if self.root_point.as_deref() != Some(root_pt) {
                self.root_point = Some(root_pt.to_vec());
                touched = touched.saturating_add(root_pt.len());
            }
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(touched.max(1)).unwrap_or(u64::MAX),
            );
        } else if req.stage == heur::ExecutionStage::Root
            && self.root_point.is_none()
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
            self.root_point = Some(cached);
        }
        self.last_stage_work = StageWorkSummary::default();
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
            None => self.select_rules_for_stage(StageSelectionInput {
                stage: req.stage,
                has_incumbent,
                has_local_inc,
                regime: req.regime,
                has_lp: req.relaxation.is_some(),
                node_lp_sub,
                root_lp_sub,
                lns_prior,
                nnz: req.model.total_nnz(),
            }),
        };
        rules.retain(|&rule| self.rule_inputs_ready(rule, req.relaxation));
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
                self.lp_cost_hint_sub_ticks,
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
                .saturating_add(verify::completion_overhead_sub_ticks(
                    req.model,
                    live_lp.as_deref(),
                    warm,
                    clock.weights(),
                ))
        };
        let attempt_comp_cap = if model_has_cont {
            attempt_cap(&self.completion, None, 0)
        } else {
            0
        };
        // A parked attempt is owed its own grant on top of the fresh attempts.
        let resume_extra = self
            .completion
            .resumable(live_lp.is_some())
            .filter(|_| model_has_cont)
            .map_or(0, |p| {
                attempt_cap(&self.completion, Some(&p.basis), p.invested_sub_ticks)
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
                adapter::root_lns_cap_sub_ticks(eff_root_lp_sub, capped_need)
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
                    self.scheduler.config().max_lns_backoff_shift
                } else {
                    self.scheduler.config().max_miss_backoff_shift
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
            if allowance.sub_ticks() == 0 {
                continue;
            }

            let rule_mark = adapter::HeurClockMark::start(clock);
            let mut frame = clock.push_frame(allowance.as_cap());
            let rule_adapter = adapter::RuleAdapter::new(rule, self.lp_policy);
            let inc_slice = self.pool.best().map(|b| b.candidate.values.as_slice());
            let cur_incumbent_state = if inc_slice.is_some()
                || (req.stage == heur::ExecutionStage::Tree
                    && req.regime.incumbent_state().is_present())
            {
                regime::IncumbentState::Present
            } else {
                regime::IncumbentState::Absent
            };
            let rule_heur_policy = if rule.lns_class() == heur::LnsClass::Lns {
                adapter::cap_submip_policy(self.heur_policy, allowance.sub_ticks())
            } else {
                self.heur_policy
            };

            let run_input = heur::HeurRunInput {
                stage: req.stage,
                model: req.model,
                relaxation: req.relaxation,
                incumbent: inc_slice,
                policy: &rule_heur_policy,
                budget: allowance,
            };

            let rule_defer_completion = model_has_cont
                && !matches!(
                    rule,
                    heur::RuleFamily::FeasibilityPump | heur::RuleFamily::FeasibilityJump
                );
            let run_res = adapter::run_with_shared_structures(
                &rule_adapter,
                &self.pool,
                st,
                run_input,
                adapter::SharedLpArtifacts {
                    shared_model: self.shared_model.as_ref(),
                    warm_basis: self.warm_basis.as_ref(),
                    lowered: self.lowered.as_ref(),
                    root_point: hints.root_point.or(self.root_point.as_deref()),
                    pseudocosts: hints.pseudocosts,
                    local_boxes,
                    pre_lp_seed: self.pre_lp_seed.as_deref(),
                    live_lp: live_lp.as_deref_mut(),
                    root_row_duals: req
                        .relaxation
                        .is_some()
                        .then_some(self.root_row_duals.as_deref())
                        .flatten(),
                    lp_cost_hint_sub_ticks: self.lp_cost_hint_sub_ticks,
                    defer_completion: rule_defer_completion,
                    active_slot: req.active_slot,
                    incumbent_state: cur_incumbent_state,
                },
                adapter::RunControl {
                    cancel: req.cancel,
                    sub_presolver: req.sub_presolver,
                },
                frame.clock_mut(),
            )?;
            let _ = frame.finish();
            let (spent, rule_lp_sub) = rule_mark.finish(clock);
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
            let has_resume = self.completion.resumable(live_lp.is_some()).is_some();
            if cand.is_none()
                && (!skeletons.is_empty() || has_resume)
                && !clock.is_frame_expired()
                && !clock::CancelToken::any_cancelled(req.cancel)
            {
                verify::rank_skeletons_by_int_obj(
                    req.model,
                    req.active_slot,
                    &mut skeletons,
                    clock,
                );
                let resumed = if has_resume {
                    self.completion.take_pending()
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
                let rem_comp = stage_comp_cap.saturating_sub(comp_spent_total);
                // Keep one attempt in reserve for each later rule of the stage.
                let later_rules = u64::try_from(total_rules.saturating_sub(idx).saturating_sub(1))
                    .unwrap_or(u64::MAX);
                // The completion leaves the following fixing sub-MIP the budget it is owed.
                let submip_owed = self.lock_fixing_submip_budget(
                    &req,
                    rule,
                    run_res.lock_fixing_partial.as_ref(),
                    search_spent,
                );
                let headroom = clock
                    .frame_budget_remaining_sub_ticks()
                    .map_or(u64::MAX, |rem| rem.saturating_sub(submip_owed.unwrap_or(0)));
                let comp_cap = rem_comp
                    .saturating_sub(attempt_comp_cap.saturating_mul(later_rules))
                    .max(attempt_comp_cap.min(rem_comp))
                    .min(headroom);
                if comp_cap > 0 {
                    let weights = clock.weights();
                    let comp_mark = adapter::HeurClockMark::start(clock);
                    let mut comp_frame = clock.push_frame_sub_ticks(comp_cap);
                    let mut best_comp: Option<heur::PrimalCandidate> = None;
                    let had_incumbent = has_incumbent || !discovered.is_empty();
                    for (skel, warm, invested) in attempts {
                        let overhead = verify::completion_overhead_sub_ticks(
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
                                self.completion.park(verify::PendingCompletion {
                                    skeleton: skel,
                                    basis,
                                    invested_sub_ticks: invested,
                                });
                            }
                            break;
                        }
                        let attempt_t0 = comp_frame.elapsed_sub_ticks();
                        let grant = self
                            .completion
                            .grant_sub_ticks(comp_seed, invested)
                            .saturating_add(overhead);
                        let attempt = verify::complete_pending_skeleton(
                            req.model,
                            &skel,
                            verify::SkeletonCompletionCtx {
                                lp_policy: &self.lp_policy,
                                live_lp: live_lp.as_deref_mut(),
                                warm: warm.as_ref(),
                                work_cap: clock::QuantizedCap::from_sub_ticks(grant),
                                cancel: req.cancel,
                            },
                            comp_frame.clock_mut(),
                        )?;
                        let attempt_spent =
                            comp_frame.elapsed_sub_ticks().saturating_sub(attempt_t0);
                        self.completion.record(invested, attempt_spent, attempt.end);
                        if let Some(basis) = attempt.resume_basis {
                            self.completion.park(verify::PendingCompletion {
                                skeleton: skel,
                                basis,
                                invested_sub_ticks: invested.saturating_add(attempt_spent),
                            });
                        }
                        let skel_res = attempt.candidate;
                        if let Some(c) = skel_res
                            && best_comp
                                .as_ref()
                                .is_none_or(|prev| c.objective < prev.objective)
                        {
                            best_comp = Some(c);
                            if !had_incumbent {
                                break;
                            }
                        }
                    }
                    let _ = comp_frame.finish();
                    let (comp_spent, comp_lp_sub) = comp_mark.finish(clock);
                    comp_spent_total = comp_spent_total.saturating_add(comp_spent);
                    rule_spent_total = rule_spent_total.saturating_add(comp_spent);
                    self.last_stage_work.total_sub_ticks = self
                        .last_stage_work
                        .total_sub_ticks
                        .saturating_add(comp_spent);
                    self.last_stage_work.heur_lp_sub_ticks = self
                        .last_stage_work
                        .heur_lp_sub_ticks
                        .saturating_add(comp_lp_sub);
                    cand = best_comp;
                } else if let Some((skeleton, Some(basis), invested_sub_ticks)) =
                    attempts.into_iter().next()
                {
                    self.completion.park(verify::PendingCompletion {
                        skeleton,
                        basis,
                        invested_sub_ticks,
                    });
                }
            }

            // Independent sibling SubMip fixing pass when LockFixing fixes >= 50% of free integers.
            let mut lock_partial_fixing = run_res.lock_fixing_partial;
            if let Some(ref mut pf) = lock_partial_fixing
                && let Some(seed) = pf.seed.take()
            {
                self.pre_lp_seed = Some(seed);
            }
            if cand.is_none()
                && let Some(avail_fix_budget) = self.lock_fixing_submip_budget(
                    &req,
                    rule,
                    lock_partial_fixing.as_ref(),
                    search_spent,
                )
                && let Some(pf) = lock_partial_fixing
                && !clock.is_frame_expired()
                && !clock::CancelToken::any_cancelled(req.cancel)
            {
                let keep = pf.fixed.len().min(pf.free_integers.div_ceil(2));
                if let Some(prefix) = pf.fixed.get(..keep) {
                    let (sub_out, fix_spent, fix_lp_sub) = suite_pre_lp::run_pre_lp_fixing_submip(
                        &req,
                        &self.heur_policy,
                        &self.lp_policy,
                        prefix,
                        avail_fix_budget,
                        clock,
                    )?;
                    search_spent = search_spent.saturating_add(fix_spent);
                    rule_spent_total = rule_spent_total.saturating_add(fix_spent);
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
                        cand = Some(sub_cand);
                    } else if sub_out.presolve_infeasible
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
                                    &req,
                                    &self.heur_policy,
                                    &self.lp_policy,
                                    half_prefix,
                                    retry_cap,
                                    clock,
                                )?;
                            search_spent = search_spent.saturating_add(retry_spent);
                            rule_spent_total = rule_spent_total.saturating_add(retry_spent);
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
                                cand = Some(retry_cand);
                            }
                        }
                    }
                }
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
                            self.dual_bound,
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
                && matches!(
                    req.stage,
                    heur::ExecutionStage::Root | heur::ExecutionStage::Tree
                )
                && !req.regime.is_gap_closed()
                && !clock.is_frame_expired()
                && !clock::CancelToken::any_cancelled(req.cancel)
            {
                let rem_for_jump = req
                    .stage_budget_sub_ticks
                    .map(|cap| cap.saturating_sub(search_spent));
                if rem_for_jump != Some(0) {
                    ran_post_inc_cutoff = true;
                    let nnz_u64 = u64::try_from(nnz).unwrap_or(1);
                    let gap_factor =
                        (0.25 + 0.75 * req.regime.steering().normalized_gap).clamp(0.25, 1.0);
                    let scaled_nnz_sub = scale_sub_ticks(
                        clock::DetClock::work_units_to_sub_ticks(nnz_u64.saturating_mul(4)),
                        gap_factor,
                    );
                    let short_raw =
                        scaled_nnz_sub.max(clock::DetClock::work_units_to_sub_ticks(512));
                    let jump_cap = rem_for_jump
                        .map_or(short_raw, |rem| short_raw.min(rem))
                        .max(1);
                    let jump_budget = policy::DetBudget::from_sub_ticks(jump_cap);
                    let jump_mark = adapter::HeurClockMark::start(clock);
                    let mut jump_frame = clock.push_frame(jump_budget.as_cap());
                    let jump_adapter =
                        adapter::RuleAdapter::new(heur::RuleFamily::CutoffJump, self.lp_policy);
                    let jump_inc = self.pool.best().map(|b| b.candidate.values.as_slice());
                    let jump_input = heur::HeurRunInput {
                        stage: req.stage,
                        model: req.model,
                        relaxation: req.relaxation,
                        incumbent: jump_inc,
                        policy: &self.heur_policy,
                        budget: jump_budget,
                    };
                    let jump_res = adapter::run_with_shared_structures(
                        &jump_adapter,
                        &self.pool,
                        st,
                        jump_input,
                        adapter::SharedLpArtifacts {
                            shared_model: self.shared_model.as_ref(),
                            warm_basis: self.warm_basis.as_ref(),
                            lowered: self.lowered.as_ref(),
                            root_point: hints.root_point.or(self.root_point.as_deref()),
                            pseudocosts: hints.pseudocosts,
                            local_boxes,
                            pre_lp_seed: self.pre_lp_seed.as_deref(),
                            live_lp: None,
                            root_row_duals: None,
                            lp_cost_hint_sub_ticks: self.lp_cost_hint_sub_ticks,
                            defer_completion: false,
                            active_slot: req.active_slot,
                            incumbent_state: regime::IncumbentState::Present,
                        },
                        adapter::RunControl {
                            cancel: req.cancel,
                            sub_presolver: req.sub_presolver,
                        },
                        jump_frame.clock_mut(),
                    )?;
                    let _ = jump_frame.finish();
                    let (jump_spent, jump_lp_sub) = jump_mark.finish(clock);
                    search_spent = search_spent.saturating_add(jump_spent);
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
                    let jump_prev_best = self.pool.best().map(|e| e.candidate.objective.clone());
                    let (jump_outcome, jump_frac) = if let Some(jc) = jump_cand {
                        let jump_improved = jump_prev_best
                            .as_ref()
                            .is_none_or(|prev| jc.objective < *prev);
                        if self.pool.insert(req.model, jc.clone()) && jump_improved {
                            let frac = scheduler::compute_improvement_frac_and_ppm(
                                jump_prev_best.as_ref(),
                                &jc.objective,
                                self.dual_bound,
                            )
                            .0;
                            discovered.push(jc);
                            (scheduler::IncumbentOutcome::FoundIncumbent, frac)
                        } else {
                            (scheduler::IncumbentOutcome::NoImprovement, 0.0)
                        }
                    } else {
                        (scheduler::IncumbentOutcome::NoImprovement, 0.0)
                    };
                    let jump_lp_axis =
                        scheduler::tree_lp_axis_sub_ticks(false, node_lp_sub, root_lp_sub);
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
                }
            }
        }

        self.scheduler.merge_delta(&stage_delta);
        self.last_delta = stage_delta;

        Ok(discovered)
    }

    fn select_rules_for_stage(&self, sel: StageSelectionInput) -> Vec<heur::RuleFamily> {
        let mut out = Vec::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let std_cost = wu(u64::try_from(sel.nnz.max(1)).unwrap_or(1).max(1_024));

        match sel.stage {
            heur::ExecutionStage::PreLp => {
                out.extend_from_slice(&[
                    heur::RuleFamily::Rounding,
                    heur::RuleFamily::LockFixing,
                    heur::RuleFamily::DepGraph,
                    heur::RuleFamily::RapidClique,
                    heur::RuleFamily::Shift,
                    heur::RuleFamily::IntervalSweep,
                    heur::RuleFamily::SetCover,
                    heur::RuleFamily::FeasibilityJump,
                ]);
            }
            heur::ExecutionStage::Root => {
                if sel.has_lp {
                    out.push(heur::RuleFamily::Rounding);
                }
                if sel.has_incumbent {
                    out.extend_from_slice(&[
                        heur::RuleFamily::LockFixing,
                        heur::RuleFamily::Shift,
                        heur::RuleFamily::DepGraph,
                        heur::RuleFamily::RapidClique,
                        heur::RuleFamily::SetCover,
                        heur::RuleFamily::FeasibilityPump,
                    ]);
                    if let Some(arm) = self.scheduler.select_dive_arm(false, u8::MAX) {
                        out.push(heur::RuleFamily::Dive(arm));
                    }
                    out.extend_from_slice(&[heur::RuleFamily::CutoffJump, heur::RuleFamily::Rins]);
                    if self.pool.entries().len() >= 2 {
                        out.push(heur::RuleFamily::Crossover);
                    }
                    out.extend_from_slice(&[
                        heur::RuleFamily::Dins,
                        heur::RuleFamily::LocalBranching,
                    ]);
                } else {
                    out.extend_from_slice(&[
                        heur::RuleFamily::LockFixing,
                        heur::RuleFamily::FeasibilityJump,
                        heur::RuleFamily::FeasibilityPump,
                    ]);
                    if let Some(arm) = self.scheduler.select_dive_arm(false, u8::MAX) {
                        out.push(heur::RuleFamily::Dive(arm));
                    }
                    if sel.has_lp {
                        out.push(heur::RuleFamily::Rens);
                    }
                    out.extend_from_slice(&[
                        heur::RuleFamily::Shift,
                        heur::RuleFamily::DepGraph,
                        heur::RuleFamily::RapidClique,
                        heur::RuleFamily::SetCover,
                    ]);
                }
            }
            heur::ExecutionStage::Tree => {
                let cost_model = SuiteTreeCostModel {
                    std_cost,
                    lns_prior: sel.lns_prior,
                    scheduler: &self.scheduler,
                    submip: &self.heur_policy.submip,
                };
                let frac_freshness = if sel.has_lp && (!sel.has_incumbent || sel.has_local_inc) {
                    scheduler::SnapshotFreshness::Fresh
                } else {
                    scheduler::SnapshotFreshness::Stale
                };
                let std_pick =
                    self.scheduler
                        .select_best_tree_rule(&scheduler::TreeSelectionRequest {
                            class_filter: Some(heur::LnsClass::Standard),
                            node_lp_sub_ticks: sel.node_lp_sub,
                            root_lp_sub_ticks: sel.root_lp_sub,
                            frac_snapshot_freshness: frac_freshness,
                            regime: &sel.regime,
                            heur_policy: &self.heur_policy,
                            cost_model: &cost_model,
                            incumbent_pool_len: self.pool.entries().len(),
                        });
                if let Some(planned) = std_pick {
                    out.push(planned.rule);
                }
                if !sel.has_incumbent || sel.has_local_inc {
                    let lns_pick =
                        self.scheduler
                            .select_best_tree_rule(&scheduler::TreeSelectionRequest {
                                class_filter: Some(heur::LnsClass::Lns),
                                node_lp_sub_ticks: sel.node_lp_sub,
                                root_lp_sub_ticks: sel.root_lp_sub,
                                frac_snapshot_freshness: frac_freshness,
                                regime: &sel.regime,
                                heur_policy: &self.heur_policy,
                                cost_model: &cost_model,
                                incumbent_pool_len: self.pool.entries().len(),
                            });
                    if let Some(planned) = lns_pick {
                        out.push(planned.rule);
                    }
                }
            }
            heur::ExecutionStage::Polish => {
                if sel.has_incumbent {
                    out.push(heur::RuleFamily::Polish);
                }
            }
        }

        out
    }

    fn rule_inputs_ready(
        &self,
        rule: heur::RuleFamily,
        relaxation: Option<&space::Relaxed>,
    ) -> bool {
        let sub = &self.heur_policy.submip;
        match rule {
            heur::RuleFamily::FeasibilityPump => self
                .heur_policy
                .dive_and_pump
                .feasibility_pump_enabled
                .is_on(),
            heur::RuleFamily::Rens => {
                sub.enabled.is_on() && sub.rens_enabled.is_on() && relaxation.is_some()
            }
            heur::RuleFamily::Rins => {
                sub.enabled.is_on()
                    && sub.rins_enabled.is_on()
                    && relaxation.is_some()
                    && self.pool.best().is_some()
            }
            heur::RuleFamily::Crossover => {
                sub.enabled.is_on()
                    && sub.crossover_enabled.is_on()
                    && self.pool.entries().len() >= 2
            }
            heur::RuleFamily::Dins => {
                sub.enabled.is_on()
                    && sub.dins_enabled.is_on()
                    && relaxation.is_some()
                    && self.pool.best().is_some()
            }
            heur::RuleFamily::LocalBranching | heur::RuleFamily::Proximity => {
                sub.enabled.is_on()
                    && sub.local_branching_enabled.is_on()
                    && self.pool.best().is_some()
            }
            heur::RuleFamily::Polish => sub.enabled.is_on() && self.pool.best().is_some(),
            _ => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, space};
    use milp_model::kernel::{lp_cost, metrics, model, regime};
    use milp_model::lp_bridge::basis;
    use milp_model::policy;

    use crate::heur;
    use crate::heur::{adapter, scheduler, verify};

    #[test]
    fn suite_discovers_and_polishes_across_pre_lp_root_and_polish_stages() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..5).map(|_| b.add_binary().expect("bin")).collect();
        b.add_linear(
            vars.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
            .collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let m = metrics::Metrics::default();
        let mut suite = super::HeurSuite::new(
            policy::HeurPolicy::default(),
            policy::LpBridgePolicy::default(),
        );
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        let pre = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::PreLp,
                    model: &km,
                    relaxation: None,
                    structure: None,
                    regime: regime::SearchRegime::default(),
                    metrics: &m,
                    stage_budget_sub_ticks: None,
                    cancel: None,
                    selected_rules: None,
                    active_slot: 0,
                    sub_presolver: None,
                },
                &mut clk,
            )
            .expect("pre_lp ok");
        assert!(!pre.is_empty());

        let rel = space::Relaxed::new(vec![1.0, 1.0, 0.0, 0.0, 0.0]);
        let r_present = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(1.0),
            Some(1),
            Some(5.0),
            &m,
            0,
            regime::RegimeConfig::default(),
        );
        let _root = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    regime: r_present,
                    metrics: &m,
                    stage_budget_sub_ticks: None,
                    cancel: None,
                    selected_rules: None,
                    active_slot: 0,
                    sub_presolver: None,
                },
                &mut clk,
            )
            .expect("root ok");
        suite.notify_dual_bound_improved();

        let _polish = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Polish,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    regime: r_present,
                    metrics: &m,
                    stage_budget_sub_ticks: None,
                    cancel: None,
                    selected_rules: None,
                    active_slot: 0,
                    sub_presolver: None,
                },
                &mut clk,
            )
            .expect("polish ok");
        assert!(suite.pool.best().is_some());
    }

    #[test]
    fn pre_lp_ignores_wide_gap_while_tree_suppresses_empty_local_rens() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..5).map(|_| b.add_binary().expect("bin")).collect();
        b.add_linear(
            vars.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
            .collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let m = metrics::Metrics::new();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut suite = super::HeurSuite::new(
            policy::HeurPolicy::default(),
            policy::LpBridgePolicy::default(),
        );
        let rel = space::Relaxed::new(vec![0.4, 0.4, 0.4, 0.4, 0.4]);

        let r_wide = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(10.0),
            Some(1),
            Some(1.0),
            &m,
            0,
            regime::RegimeConfig::default(),
        );
        let pre = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::PreLp,
                    model: &km,
                    relaxation: None,
                    structure: None,
                    regime: r_wide,
                    metrics: &m,
                    stage_budget_sub_ticks: None,
                    cancel: None,
                    selected_rules: None,
                    active_slot: 0,
                    sub_presolver: None,
                },
                &mut clk,
            )
            .expect("pre_lp wide gap ok");
        assert!(!pre.is_empty());

        // Tree with open gap and empty local pool treats incumbent as present globally and
        // avoids launching Rens LNS sub-MIPs on an unseeded worker pool.
        let lns_prior = scheduler::LnsCostPrior::for_model(&clk.weights(), &km, 0);
        let tree_with_gap = suite.select_rules_for_stage(super::StageSelectionInput {
            stage: heur::ExecutionStage::Tree,
            has_incumbent: true,
            has_local_inc: false,
            regime: r_wide,
            has_lp: true,
            node_lp_sub: clock::DetClock::work_units_to_sub_ticks(65_536),
            root_lp_sub: 0,
            lns_prior,
            nnz: km.total_nnz(),
        });
        assert!(!tree_with_gap.contains(&heur::RuleFamily::Rens));
        assert!(rel.width() == 5);
    }

    #[test]
    fn root_jump_runs_without_quadratic_or_tiny_clamp_and_skips_unseeded_crossover() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
        b.add_linear(
            vars.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
            .collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut suite = super::HeurSuite::new(
            policy::HeurPolicy::default(),
            policy::LpBridgePolicy::default(),
        );
        let m = metrics::Metrics::default();
        let rel = space::Relaxed::new(vec![0.4; 6]);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        let found = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    regime: regime::SearchRegime::default(),
                    metrics: &m,
                    stage_budget_sub_ticks: Some(clock::DetClock::work_units_to_sub_ticks(65_536)),
                    cancel: None,
                    selected_rules: Some(&[heur::RuleFamily::FeasibilityJump]),
                    active_slot: 0,
                    sub_presolver: None,
                },
                &mut clk,
            )
            .expect("jump ok");
        assert!(!found.is_empty());

        // Single-entry pool Crossover must not increment Crossover misses or run zero-LP build work.
        let mut single_suite = super::HeurSuite::new(
            policy::HeurPolicy::default(),
            policy::LpBridgePolicy::default(),
        );
        if let Some(first_cand) = found.first() {
            assert!(single_suite.pool.insert(&km, first_cand.clone()));
        }
        assert_eq!(single_suite.pool.entries().len(), 1);
        let r_wide = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(10.0),
            Some(1),
            Some(1.0),
            &m,
            0,
            regime::RegimeConfig::default(),
        );
        let _ = single_suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Tree,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    regime: r_wide,
                    metrics: &m,
                    stage_budget_sub_ticks: Some(clock::DetClock::work_units_to_sub_ticks(32_768)),
                    cancel: None,
                    selected_rules: Some(&[heur::RuleFamily::Crossover]),
                    active_slot: 0,
                    sub_presolver: None,
                },
                &mut clk,
            )
            .expect("cross ok");
        assert_eq!(
            single_suite
                .scheduler
                .account(heur::RuleFamily::Crossover)
                .calls,
            0
        );
    }

    #[test]
    fn pre_lp_elastic_budget_allows_later_rules_to_use_unspent_stage_balance() {
        let mut b = problem::builder::Builder::new();
        let u: Vec<_> = (0..4).map(|_| b.add_binary().expect("u")).collect();
        let x: Vec<_> = (0..8).map(|_| b.add_binary().expect("x")).collect();
        let tag = problem::constraint::Tag::new(0);
        b.add_linear(
            u.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::le(2_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("u_cap");
        for i in 0..4 {
            let (Some(&ui), Some(&x0), Some(&x1)) = (u.get(i), x.get(i * 2), x.get(i * 2 + 1))
            else {
                continue;
            };
            b.add_linear(
                [(x0, 1_i64), (ui, -1_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("vub0");
            b.add_linear(
                [(x1, 1_i64), (ui, -1_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("vub1");
        }
        if let (Some(&x0), Some(&x2), Some(&x4), Some(&x6)) =
            (x.first(), x.get(2), x.get(4), x.get(6))
        {
            b.add_linear(
                [(x0, 1_i64), (x2, 1_i64)],
                problem::scalar::LinearRange::eq(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("eq0");
            b.add_linear(
                [(x4, 1_i64), (x6, 1_i64)],
                problem::scalar::LinearRange::eq(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("eq1");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            Vec::<(problem::column::Id, i64)>::new(),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l0");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut suite = super::HeurSuite::new(
            policy::HeurPolicy::default(),
            policy::LpBridgePolicy::default(),
        );
        let m = metrics::Metrics::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let found = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::PreLp,
                    model: &km,
                    relaxation: None,
                    structure: None,
                    regime: regime::SearchRegime::default(),
                    metrics: &m,
                    stage_budget_sub_ticks: Some(clock::DetClock::work_units_to_sub_ticks(8_192)),
                    cancel: None,
                    selected_rules: Some(&[
                        heur::RuleFamily::SetCover,
                        heur::RuleFamily::RapidClique,
                        heur::RuleFamily::FeasibilityJump,
                    ]),
                    active_slot: 0,
                    sub_presolver: None,
                },
                &mut clk,
            )
            .expect("pre_lp ok");
        assert!(!found.is_empty());
    }

    #[test]
    fn tree_lns_respects_scheduler_roi_decay_and_mixed_split_reserves_completion() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 2_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 3_i64), (x1, 2_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let lp_pol = policy::LpBridgePolicy::default();

        let wu = clock::DetClock::work_units_to_sub_ticks;
        let (search_cap, reserve) = super::super::adapter_budget::split_mixed_integer_frame_budget(
            &km,
            &lp_pol,
            Some(wu(100_000)),
        )
        .expect("mixed model reserves completion budget");
        assert!(reserve >= wu(25_000) && search_cap <= wu(75_000));

        // After consecutive LNS misses, Tree cooldown backs off smoothly up to max_lns_backoff_shift.
        let mut suite = super::HeurSuite::new(policy::HeurPolicy::default(), lp_pol);
        for _ in 0..4 {
            suite.scheduler.record_rule_outcome(
                heur::ExecutionStage::Tree,
                Some(heur::RuleFamily::Rins),
                scheduler::IncumbentOutcome::NoImprovement,
                0.0,
                wu(65_536),
                wu(100_000),
            );
        }
        let max_lns_shift = suite.scheduler.config().max_lns_backoff_shift;
        assert_eq!(
            suite.scheduler.tree_rule_cooldown_sub_ticks(
                heur::RuleFamily::Rins,
                wu(32_768),
                &suite.heur_policy.submip,
            ),
            wu(32_768) << 4_u32.min(max_lns_shift)
        );
    }

    #[test]
    fn sibling_completion_recovers_mixed_integer_skeleton_and_accounts_lp_work() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 3_i64), (x1, 2_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64), (z, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");

        let lp_pol = policy::LpBridgePolicy::default();
        let mut suite = super::HeurSuite::new(policy::HeurPolicy::default(), lp_pol);
        let mut m = metrics::Metrics::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        m.record_phase(metrics::Phase::RootLp, wu(8_192));

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut outer = clk.push_frame_sub_ticks(wu(262_144));
        let rel = milp_core::space::Relaxed::new(vec![0.4, 0.7, 1.4]);
        let found = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    regime: regime::SearchRegime::default(),
                    metrics: &m,
                    stage_budget_sub_ticks: Some(wu(1_024)),
                    cancel: None,
                    selected_rules: Some(&[heur::RuleFamily::Rounding]),
                    active_slot: 0,
                    sub_presolver: None,
                },
                outer.clock_mut(),
            )
            .expect("sibling completion run ok");
        let _ = outer.finish();

        assert!(
            !found.is_empty(),
            "Rounding skeleton must complete in sibling frame despite 1k WU stage budget"
        );
        assert!(
            suite.last_stage_work().heur_lp_sub_ticks > 0,
            "sibling LP completion must account non-zero heur_lp_sub_ticks"
        );
    }

    #[test]
    fn multi_rule_sibling_completion_does_not_starve_later_constructive_rules() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 3_i64), (x1, 2_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64), (z, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");

        let lp_pol = policy::LpBridgePolicy::default();
        let mut suite = super::HeurSuite::new(policy::HeurPolicy::default(), lp_pol);
        let mut m = metrics::Metrics::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        m.record_phase(metrics::Phase::RootLp, wu(8_192));

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let stage_cap = wu(8_192);
        let headroom = adapter::sibling_completion_cap_sub(&km, &m, None).min(stage_cap);
        let mut outer = clk.push_frame_sub_ticks(stage_cap.saturating_add(headroom));
        let rel = milp_core::space::Relaxed::new(vec![0.4, 0.7, 1.4]);
        let _ = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    regime: regime::SearchRegime::default(),
                    metrics: &m,
                    stage_budget_sub_ticks: Some(stage_cap),
                    cancel: None,
                    selected_rules: Some(&[
                        heur::RuleFamily::Rounding,
                        heur::RuleFamily::LockFixing,
                        heur::RuleFamily::Shift,
                    ]),
                    active_slot: 0,
                    sub_presolver: None,
                },
                outer.clock_mut(),
            )
            .expect("multi-rule stage ok");
        assert!(
            !outer.is_expired(),
            "Rule 0 must not expire outer stage frame"
        );
        let _ = outer.finish();
        assert!(
            suite.scheduler.account(heur::RuleFamily::LockFixing).calls > 0,
            "LockFixing must still execute after Rule 0 sibling completion"
        );
    }

    #[test]
    fn root_lns_budget_scales_continuously_with_root_lp_and_useful_call() {
        let wu = clock::DetClock::work_units_to_sub_ticks;

        // Twice the root LP, raised to one useful call; no cap before a root LP.
        let mut prev = 0;
        for root_lp in [1_u64, 1_000, 12_000, 100_000, 4_000_000] {
            for useful in [1_u64, 5_000, 50_000, 9_000_000] {
                let cap = adapter::root_lns_cap_sub_ticks(wu(root_lp), wu(useful));
                assert_eq!(cap, Some(wu((2 * root_lp).max(useful))));
            }
            let cap = adapter::root_lns_cap_sub_ticks(wu(root_lp), 0).unwrap_or(0);
            assert!(cap > prev);
            prev = cap;
        }
        assert_eq!(adapter::root_lns_cap_sub_ticks(0, wu(5_000)), None);

        let mut base_pol = policy::HeurPolicy::default();
        base_pol.submip.submip_work_cap = policy::DetBudget::from_ticks(4_096);
        let clamped = adapter::cap_submip_policy(base_pol, wu(24_000));
        assert_eq!(
            clamped.submip.submip_work_cap.sub_ticks(),
            policy::DetBudget::from_sub_ticks(wu(24_000)).sub_ticks()
        );
    }

    #[test]
    fn root_lns_execution_caps_useful_cost_at_submip_work_cap() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let submip_cap = policy::HeurPolicy::default()
            .submip
            .submip_work_cap
            .sub_ticks();

        // Scale across model size and LNS rule count K = 1 (no incumbent) and K = 3 (with incumbent).
        for n in [4_usize, 16] {
            let mut b = problem::builder::Builder::new();
            let cols: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
            b.add_linear(
                cols.iter().map(|&c| (c, 1_i64)),
                problem::scalar::LinearRange::ge(2_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("cov");
            b.add_level(
                problem::objective::Sense::Minimize,
                cols.iter()
                    .enumerate()
                    .map(|(i, &c)| (c, i64::try_from(i.saturating_add(1)).unwrap_or(1))),
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let rel = space::Relaxed::new(vec![0.5_f64; n]);

            for with_inc in [false, true] {
                let mut suite = super::HeurSuite::new(
                    policy::HeurPolicy::default(),
                    policy::LpBridgePolicy::default(),
                );
                if with_inc {
                    suite.pool.insert(
                        &km,
                        heur::PrimalCandidate {
                            values: vec![milp_exact::number::Rational::one(); n],
                            objective: milp_exact::number::Rational::from(
                                i64::try_from(n.saturating_mul(n + 1) / 2).unwrap_or(1),
                            ),
                            source: heur::CandidateSource::Rounding,
                            rule: Some(heur::RuleFamily::Rounding),
                        },
                    );
                }
                let rules: &[heur::RuleFamily] = if with_inc {
                    &[
                        heur::RuleFamily::Rens,
                        heur::RuleFamily::Rins,
                        heur::RuleFamily::Proximity,
                    ]
                } else {
                    &[heur::RuleFamily::Rens]
                };
                let mut m = metrics::Metrics::default();
                // RootLp > submip_work_cap (2,048 ticks quantized = 2,150,400 WU); uncapped 2 * RootLp = 8M WU.
                m.record_phase(metrics::Phase::RootLp, wu(4_000_000));
                let regime = regime::SearchRegime::from_f64_bounds_and_metrics(
                    None,
                    Some(1),
                    Some(1.0),
                    &m,
                    0,
                    regime::RegimeConfig::default(),
                );
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

                // Below quantized submip_work_cap (1.5M WU < 2,150,400 WU): skipped cleanly.
                let _ = suite
                    .run_stage(
                        super::SuiteStageRequest {
                            stage: heur::ExecutionStage::Root,
                            model: &km,
                            relaxation: Some(&rel),
                            structure: None,
                            regime,
                            metrics: &m,
                            stage_budget_sub_ticks: Some(wu(1_500_000)),
                            cancel: None,
                            selected_rules: Some(rules),
                            active_slot: 0,
                            sub_presolver: None,
                        },
                        &mut clk,
                    )
                    .expect("below cap skipped ok");
                assert_eq!(suite.scheduler.account(heur::RuleFamily::Rens).calls, 0);

                // Above quantized submip_work_cap (3M WU >= 2,150,400 WU, < uncapped 8M WU): runs
                // cleanly, even when K = 3 sets elastic_cap = 1.5M WU < submip_work_cap.
                let _ = suite
                    .run_stage(
                        super::SuiteStageRequest {
                            stage: heur::ExecutionStage::Root,
                            model: &km,
                            relaxation: Some(&rel),
                            structure: None,
                            regime,
                            metrics: &m,
                            stage_budget_sub_ticks: Some(wu(3_000_000)),
                            cancel: None,
                            selected_rules: Some(rules),
                            active_slot: 0,
                            sub_presolver: None,
                        },
                        &mut clk,
                    )
                    .expect("capped root lns runs ok");
                let total_lns_calls: u64 = rules
                    .iter()
                    .map(|&r| suite.scheduler.account(r).calls)
                    .sum();
                assert!(total_lns_calls >= 1, "n={n} with_inc={with_inc}");
                assert!(suite.last_stage_work.sub_mip_sub_ticks > 0);
            }

            // RootLp == 0 keeps prior setup-only, and ExpiredBeforeRoot (2 * cap) stays bounded by submip_cap.
            let mut suite_samples = super::HeurSuite::new(
                policy::HeurPolicy::default(),
                policy::LpBridgePolicy::default(),
            );
            suite_samples.scheduler.record_submip_reach(
                heur::RuleFamily::Rens,
                submip_cap,
                heur::submip::SubMipReach::ExpiredBeforeRoot,
            );
            let m_zero = metrics::Metrics::default();
            let reg_zero = regime::SearchRegime::default();
            let mut clk_s =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let _ = suite_samples
                .run_stage(
                    super::SuiteStageRequest {
                        stage: heur::ExecutionStage::Root,
                        model: &km,
                        relaxation: Some(&rel),
                        structure: None,
                        regime: reg_zero,
                        metrics: &m_zero,
                        stage_budget_sub_ticks: Some(submip_cap),
                        cancel: None,
                        selected_rules: Some(&[heur::RuleFamily::Rens]),
                        active_slot: 0,
                        sub_presolver: None,
                    },
                    &mut clk_s,
                )
                .expect("expired sample stays capped ok");
            assert_eq!(
                suite_samples
                    .scheduler
                    .account(heur::RuleFamily::Rens)
                    .calls,
                1
            );

            // SuiteTreeCostModel also caps Lns need at submip_work_cap.
            use crate::heur::scheduler::TreeCostModel as _;
            let mut m_tree = metrics::Metrics::default();
            m_tree.record_phase(metrics::Phase::RootLp, wu(6_000_000));
            m_tree.record_phase(metrics::Phase::NodeLp, wu(4_000_000));
            let cm = super::SuiteTreeCostModel {
                std_cost: wu(16_384),
                lns_prior: scheduler::LnsCostPrior::for_tree(wu(32_768), km.total_nnz(), &m_tree),
                scheduler: &suite_samples.scheduler,
                submip: &suite_samples.heur_policy.submip,
            };
            assert_eq!(cm.lns_need_sub_ticks(heur::RuleFamily::Rens), submip_cap);

            // Disabled / zero-capped submip policy omits LNS execution cleanly even without stage cap.
            let mut off_pol = policy::HeurPolicy::default();
            off_pol.submip.enabled = policy::Switch::Off;
            off_pol.submip.submip_work_cap = policy::DetBudget::ZERO;
            let mut suite_off = super::HeurSuite::new(off_pol, policy::LpBridgePolicy::default());
            let _ = suite_off
                .run_stage(
                    super::SuiteStageRequest {
                        stage: heur::ExecutionStage::Root,
                        model: &km,
                        relaxation: Some(&rel),
                        structure: None,
                        regime: reg_zero,
                        metrics: &m_tree,
                        stage_budget_sub_ticks: None,
                        cancel: None,
                        selected_rules: Some(&[heur::RuleFamily::Rens]),
                        active_slot: 0,
                        sub_presolver: None,
                    },
                    &mut clk_s,
                )
                .expect("disabled submip skipped ok");
            assert_eq!(suite_off.scheduler.account(heur::RuleFamily::Rens).calls, 0);
        }
    }

    #[test]
    fn pre_lp_fixing_submip_budget_scales_smoothly_with_nnz() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let sub_pol = policy::SubMipPolicy::default();

        // Standard MIP with 6_000 nonzeros grants 6_000 * 8 = 48_000 WU.
        let mut mb = problem::builder::Builder::new();
        let vars: Vec<_> = (0..100).map(|_| mb.add_binary().unwrap()).collect();
        let tag = problem::constraint::Tag::new(0);
        for _ in 0..60 {
            mb.add_linear(
                vars.iter().map(|&c| (c, 1_i64)),
                problem::scalar::LinearRange::ge(2_i64),
                problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        mb.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&c| (c, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        assert_eq!(
            adapter::pre_lp_fixing_submip_cap_sub(&km, &sub_pol),
            wu(48_000)
        );

        // Smaller NNZ (80 nonzeros) smoothly hits the 8_192 WU floor without shape blacklists.
        let mut sw = problem::builder::Builder::new();
        let sw_vars: Vec<_> = (0..400).map(|_| sw.add_binary().unwrap()).collect();
        for r in 0..40 {
            let i = r * 10;
            if let (Some(&v0), Some(&v1)) = (sw_vars.get(i), sw_vars.get(i + 1)) {
                sw.add_linear(
                    [(v0, 1_i64), (v1, 1_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    problem::constraint::Origin::Model(tag),
                )
                .unwrap();
            }
        }
        sw.add_level(
            problem::objective::Sense::Minimize,
            sw_vars.iter().map(|&c| (c, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let sw_prob = sw.build().unwrap();
        let sw_km = model::Model::from_problem(&sw_prob).unwrap();
        assert_eq!(
            adapter::pre_lp_fixing_submip_cap_sub(&sw_km, &sub_pol),
            wu(8_192)
        );
    }

    #[test]
    fn suite_forwards_live_lp_row_duals_and_lp_cost_hint_cleanly() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");

        let lp_pol = policy::LpBridgePolicy::default();
        let mut live_lp = milp_model::lp_bridge::session::LpSession::from_kernel_model(&km, lp_pol)
            .expect("live_lp");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut outer = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let root_req = milp_model::lp_bridge::session::LpRequest::from_policy(&lp_pol)
            .with_bound_mode(policy::BoundEvalMode::SteeringOnly);
        let _ = live_lp
            .solve(root_req, None, outer.clock_mut())
            .expect("solve ok");
        let orig_primal = live_lp.primal_iterate().expect("primal");

        let mut suite = super::HeurSuite::new(policy::HeurPolicy::default(), lp_pol);
        suite.set_root_row_duals(Some(vec![1.0, 1.0]));
        suite.set_lp_cost_hint_sub_ticks(clock::DetClock::work_units_to_sub_ticks(8_192));
        let m = metrics::Metrics::default();
        let rel = space::Relaxed::new(orig_primal.clone());
        let cands = suite
            .run_rules_with_live_lp(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    regime: regime::SearchRegime::default(),
                    metrics: &m,
                    stage_budget_sub_ticks: Some(clock::DetClock::work_units_to_sub_ticks(65_536)),
                    cancel: None,
                    selected_rules: Some(&[
                        heur::RuleFamily::SetCover,
                        heur::RuleFamily::FeasibilityPump,
                        heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional),
                    ]),
                    active_slot: 0,
                    sub_presolver: None,
                },
                crate::heur::dive::DiveHints::default(),
                None,
                Some(&mut live_lp),
                outer.clock_mut(),
            )
            .expect("run_rules_with_live_lp ok");
        let _ = outer.finish();
        assert!(!cands.is_empty());
        assert_eq!(live_lp.primal_iterate(), Some(orig_primal));
    }

    #[test]
    fn suite_records_honest_lns_slots_and_runs_scheduled_tree_lns_without_floor() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let wu = clock::DetClock::work_units_to_sub_ticks;

        let mut suite = super::HeurSuite::new(
            policy::HeurPolicy::default(),
            policy::LpBridgePolicy::default(),
        );
        suite.pool.insert(
            &km,
            heur::PrimalCandidate {
                values: vec![
                    milp_exact::number::Rational::one(),
                    milp_exact::number::Rational::zero(),
                ],
                objective: milp_exact::number::Rational::one(),
                source: heur::CandidateSource::Rounding,
                rule: Some(heur::RuleFamily::Rounding),
            },
        );
        let rel = space::Relaxed::new(vec![0.5_f64, 0.5_f64]);
        let mut m = metrics::Metrics::default();
        m.record_phase(metrics::Phase::NodeLp, wu(1_000_000));
        let r_wide = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(10.0),
            Some(1),
            Some(1.0),
            &m,
            0,
            regime::RegimeConfig::default(),
        );
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        // The tree scheduler priced the call, so a small scheduled tree LNS runs: no fixed floor.
        let _ = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Tree,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    regime: r_wide,
                    metrics: &m,
                    stage_budget_sub_ticks: Some(wu(2_048)),
                    cancel: None,
                    selected_rules: Some(&[heur::RuleFamily::Rins]),
                    active_slot: 0,
                    sub_presolver: None,
                },
                &mut clk,
            )
            .expect("tree run ok");
        assert_eq!(suite.scheduler.account(heur::RuleFamily::Rins).calls, 1);

        // Root LNS miss spending < 8_192 WU records honestly on RuleFamily::Rins.
        let _ = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    regime: r_wide,
                    metrics: &m,
                    stage_budget_sub_ticks: Some(wu(2_048)),
                    cancel: None,
                    selected_rules: Some(&[heur::RuleFamily::Rins]),
                    active_slot: 0,
                    sub_presolver: None,
                },
                &mut clk,
            )
            .expect("root miss ok");
        assert_eq!(suite.scheduler.account(heur::RuleFamily::Rins).calls, 2);
        assert_eq!(
            suite
                .scheduler
                .account(heur::RuleFamily::Rins)
                .consecutive_misses,
            2
        );

        // A larger tree LNS also records on RuleFamily::Rins.
        let _ = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Tree,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    regime: r_wide,
                    metrics: &m,
                    stage_budget_sub_ticks: Some(wu(32_768)),
                    cancel: None,
                    selected_rules: Some(&[heur::RuleFamily::Rins]),
                    active_slot: 0,
                    sub_presolver: None,
                },
                &mut clk,
            )
            .expect("tree run ok");
        assert_eq!(suite.scheduler.account(heur::RuleFamily::Rins).calls, 3);
    }

    #[test]
    fn tree_lns_schedules_and_executes_under_nominal_gap_after_first_miss_without_lockout() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let wu = clock::DetClock::work_units_to_sub_ticks;

        let mut suite = super::HeurSuite::new(
            policy::HeurPolicy::default(),
            policy::LpBridgePolicy::default(),
        );
        suite.pool.insert(
            &km,
            heur::PrimalCandidate {
                values: vec![
                    milp_exact::number::Rational::one(),
                    milp_exact::number::Rational::zero(),
                ],
                objective: milp_exact::number::Rational::one(),
                source: heur::CandidateSource::Rounding,
                rule: Some(heur::RuleFamily::Rounding),
            },
        );

        // Simulate 1st miss at checkpoint 16,384 WU.
        let min_lns = wu(32_768);
        suite.scheduler.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(heur::RuleFamily::Rins),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            min_lns,
            wu(16_384),
        );

        // Advance NodeLp by 2x base cooldown (65,536 WU) -> total 81,920 WU.
        let mut m = metrics::Metrics::default();
        m.record_phase(metrics::Phase::NodeLp, wu(81_920));
        let r_nominal = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(11.0),
            Some(1),
            Some(10.0),
            &m,
            suite.scheduler.global_consecutive_misses(),
            regime::RegimeConfig::default(),
        );

        assert!(suite.scheduler.is_tree_rule_due(
            heur::RuleFamily::Rins,
            wu(81_920),
            min_lns,
            &suite.heur_policy.submip,
        ));

        let rel = space::Relaxed::new(vec![0.5_f64, 0.5_f64]);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let _ = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Tree,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    regime: r_nominal,
                    metrics: &m,
                    stage_budget_sub_ticks: None,
                    cancel: None,
                    selected_rules: Some(&[heur::RuleFamily::Rins]),
                    active_slot: 0,
                    sub_presolver: None,
                },
                &mut clk,
            )
            .expect("nominal tree LNS run ok");
        assert_eq!(suite.scheduler.account(heur::RuleFamily::Rins).calls, 2);
        assert_eq!(
            suite
                .scheduler
                .account(heur::RuleFamily::Rins)
                .last_lp_axis_sub_ticks,
            wu(81_920)
        );
    }

    /// Facility model `y_i <= 10 x_i`, `sum y_i >= 5n`: every rounded point needs completion.
    fn facility_model(n: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let mut ys = Vec::new();
        for i in 0..n {
            let x = b.add_binary().expect("x");
            let y = b.add_continuous(0_i64, 10_i64).expect("y");
            b.add_linear(
                [(y, 1_i64), (x, -10_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(i).unwrap_or(0),
                )),
            )
            .expect("link");
            ys.push((x, y));
        }
        let demand = i64::try_from(n.saturating_mul(5)).unwrap_or(i64::MAX);
        b.add_linear(
            ys.iter().map(|&(_, y)| (y, 1_i64)),
            problem::scalar::LinearRange::ge(demand),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(u32::MAX)),
        )
        .expect("demand");
        b.add_level(
            problem::objective::Sense::Minimize,
            ys.iter().enumerate().flat_map(|(i, &(x, y))| {
                [(x, 7_i64 + i64::try_from(i % 3).unwrap_or(0)), (y, 1_i64)]
            }),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        model::Model::from_problem(&prob).expect("km")
    }

    /// Capacitated fixed-charge transport on `n` facilities and `n` customers: a rounding of the
    /// facilities changes their capacities, which re-routes the flows.
    fn transport_model(n: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let demand = 4_i64;
        let cap = 2 * demand;
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        let flows: Vec<Vec<_>> = (0..n)
            .map(|_| {
                (0..n)
                    .map(|_| b.add_continuous(0_i64, demand).expect("f"))
                    .collect()
            })
            .collect();
        let tag = |t: usize| {
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(t).expect("tag"),
            ))
        };
        for (i, (&x, row)) in xs.iter().zip(&flows).enumerate() {
            b.add_linear(
                row.iter().map(|&f| (f, 1_i64)).chain([(x, -cap)]),
                problem::scalar::LinearRange::le(0_i64),
                tag(i),
            )
            .expect("cap");
        }
        // Unmet demand is penalized, so every rounding of the facilities is feasible.
        let unmet: Vec<_> = (0..n)
            .map(|_| b.add_continuous(0_i64, demand).expect("u"))
            .collect();
        for (j, &u) in unmet.iter().enumerate() {
            b.add_linear(
                flows
                    .iter()
                    .filter_map(|row| row.get(j).map(|&f| (f, 1_i64)))
                    .chain([(u, 1_i64)]),
                problem::scalar::LinearRange::ge(demand),
                tag(n + j),
            )
            .expect("demand");
        }
        let cost = |i: usize, j: usize| 1 + i64::try_from((i * 7 + j * 3) % 11).expect("c");
        b.add_level(
            problem::objective::Sense::Minimize,
            xs.iter()
                .enumerate()
                .map(|(i, &x)| (x, 10 * i64::try_from(i % 5).expect("f")))
                .chain(flows.iter().enumerate().flat_map(|(i, row)| {
                    row.iter().enumerate().map(move |(j, &f)| (f, cost(i, j)))
                }))
                .chain(unmet.iter().map(|&u| (u, 100_i64))),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        model::Model::from_problem(&prob).expect("km")
    }

    /// Root LP of `km` solved on a live session, with its primal and measured cost.
    fn solved_live_lp(
        km: &model::Model,
        lp_pol: policy::LpBridgePolicy,
        clk: &mut clock::DetClock,
    ) -> (
        milp_model::lp_bridge::session::LpSession,
        Vec<f64>,
        metrics::Metrics,
    ) {
        let mut live_lp = milp_model::lp_bridge::session::LpSession::from_kernel_model(km, lp_pol)
            .expect("live_lp");
        let req = milp_model::lp_bridge::session::LpRequest::from_policy(&lp_pol)
            .with_bound_mode(policy::BoundEvalMode::SteeringOnly);
        let t0 = clk.spent_sub_ticks();
        let _ = live_lp.solve(req, None, clk).expect("solve ok");
        let root_lp = clk.spent_sub_ticks().saturating_sub(t0).max(1);
        let mut m = metrics::Metrics::default();
        m.record_phase(metrics::Phase::RootLp, root_lp);
        m.merge_lp_cost(lp_cost::LpCostRecord::measured_anchored(
            root_lp,
            root_lp,
            km.total_nnz(),
        ));
        let primal = live_lp.primal_iterate().expect("primal");
        (live_lp, primal, m)
    }

    fn root_rounding_on_live_lp(
        suite: &mut super::HeurSuite,
        km: &model::Model,
        rel: &space::Relaxed,
        m: &metrics::Metrics,
        live_lp: &mut milp_model::lp_bridge::session::LpSession,
        clk: &mut clock::DetClock,
    ) -> Vec<heur::PrimalCandidate> {
        suite
            .run_rules_with_live_lp(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: km,
                    relaxation: Some(rel),
                    structure: None,
                    regime: regime::SearchRegime::default(),
                    metrics: m,
                    stage_budget_sub_ticks: Some(clock::DetClock::work_units_to_sub_ticks(262_144)),
                    cancel: None,
                    selected_rules: Some(&[heur::RuleFamily::Rounding]),
                    active_slot: 0,
                    sub_presolver: None,
                },
                crate::heur::dive::DiveHints::default(),
                None,
                Some(live_lp),
                clk,
            )
            .expect("run_rules_with_live_lp ok")
    }

    #[test]
    fn rounding_skeleton_completes_warm_on_live_lp_across_scaling_ladder() {
        let lp_pol = policy::LpBridgePolicy::default();
        for n in [4_usize, 16, 64] {
            let km = facility_model(n);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let (mut live_lp, primal, m) = solved_live_lp(&km, lp_pol, &mut clk);
            let mut suite = super::HeurSuite::new(policy::HeurPolicy::default(), lp_pol);
            let rel = space::Relaxed::new(primal.clone());
            let cands = root_rounding_on_live_lp(&mut suite, &km, &rel, &m, &mut live_lp, &mut clk);
            assert!(!cands.is_empty(), "n={n}: rounded point not completed");
            // The completion ran on the live LP and handed it back unchanged.
            assert_eq!(live_lp.primal_iterate(), Some(primal), "n={n}");
            assert!(!suite.completion.resumable(true).is_some(), "n={n}");
        }
    }

    /// Work one fixed-integer re-solve may spend before its first budget check: the start
    /// refactorization of a loaded basis, its initial reprice/update pass, and one pivot.
    fn simplex_check_quantum_sub(
        live_lp: &mut milp_model::lp_bridge::session::LpSession,
        lp_pol: policy::LpBridgePolicy,
        clk: &mut clock::DetClock,
    ) -> u64 {
        let hold = live_lp.hold();
        let basis = live_lp.capture_basis(basis::CaptureWeights::Include);
        live_lp.load_basis(&basis).expect("load");
        live_lp.settle_owed(clk);
        let req = milp_model::lp_bridge::session::LpRequest::from_policy(&lp_pol)
            .with_budget(lp_pol.max_node_pivots, policy::DetBudget::from_sub_ticks(1))
            .with_bound_mode(policy::BoundEvalMode::SteeringOnly);
        let t0 = clk.spent_sub_ticks();
        let _ = live_lp.solve(req, None, clk).expect("solve");
        let start = clk.spent_sub_ticks().saturating_sub(t0);
        live_lp.resume(&hold).expect("resume");
        live_lp.settle_owed(clk);
        // `start` only captures `refactor_start` (stopping before `reprice` / one pivot's
        // linear + Forrest-Tomlin/DSE updates), so reserve a second `start` beside
        // `SIMPLEX_PIVOT_OPS` for those non-fixed per-pivot operations.
        start.saturating_mul(2).saturating_add(
            clk.weights()
                .charge_for(clock::CounterFamily::Engine, clock::SIMPLEX_PIVOT_OPS),
        )
    }

    #[test]
    fn starved_completion_resumes_from_its_investment_until_it_settles() {
        let lp_pol = policy::LpBridgePolicy::default();
        for n in [8_usize, 16, 32] {
            let km = transport_model(n);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let weights = clk.weights();
            let (mut live_lp, primal, full) = solved_live_lp(&km, lp_pol, &mut clk);
            let quantum = simplex_check_quantum_sub(&mut live_lp, lp_pol, &mut clk);
            // Measure one uncapped completion, then seed the smallest measured LP cost.
            let mut probe = super::HeurSuite::new(policy::HeurPolicy::default(), lp_pol);
            let rel = space::Relaxed::new(primal.clone());
            let found_probe =
                root_rounding_on_live_lp(&mut probe, &km, &rel, &full, &mut live_lp, &mut clk);
            assert!(!found_probe.is_empty(), "n={n}");
            let uncapped = probe.completion.grant_sub_ticks(1, 0);
            let mut m = metrics::Metrics::default();
            m.merge_lp_cost(lp_cost::LpCostRecord::measured_anchored(
                1,
                1,
                km.total_nnz(),
            ));
            let seed = adapter::sibling_completion_cap_sub(&km, &m, None);
            let mut suite = super::HeurSuite::new(policy::HeurPolicy::default(), lp_pol);
            // Each call runs one attempt: (grant, spent, end).
            let mut attempts: Vec<(u64, u64, verify::AttemptEnd)> = Vec::new();
            let mut found = false;
            for _ in 0..24 {
                let (warm, invested) = suite
                    .completion
                    .resumable(true)
                    .map_or((None, 0), |p| (Some(p.basis.clone()), p.invested_sub_ticks));
                let overhead = verify::completion_overhead_sub_ticks(
                    &km,
                    Some(&live_lp),
                    warm.as_ref(),
                    weights,
                );
                let grant = suite
                    .completion
                    .grant_sub_ticks(seed, invested)
                    .saturating_add(overhead);
                let cands =
                    root_rounding_on_live_lp(&mut suite, &km, &rel, &m, &mut live_lp, &mut clk);
                assert_eq!(live_lp.primal_iterate(), Some(primal.clone()), "n={n}");
                if cands.is_empty() {
                    let after = suite.completion.resumable(true).expect("parked");
                    let spent = after.invested_sub_ticks.saturating_sub(invested);
                    attempts.push((grant, spent, verify::AttemptEnd::Expired));
                } else {
                    let total = suite.completion.grant_sub_ticks(1, 0);
                    attempts.push((
                        grant,
                        total.saturating_sub(invested),
                        verify::AttemptEnd::Settled,
                    ));
                    found = true;
                    break;
                }
            }
            assert!(found, "n={n}: resumed completion never settled");
            assert!(suite.completion.resumable(true).is_none(), "n={n}");
            assert!(
                attempts.len() >= 2,
                "n={n}: the seed did not starve the first attempt"
            );
            for &(grant, spent, end) in &attempts {
                if end == verify::AttemptEnd::Expired {
                    assert!(
                        spent <= grant.saturating_add(quantum),
                        "n={n}: expired attempt spent {spent} over grant {grant} + {quantum}"
                    );
                }
            }
            let count = u64::try_from(attempts.len()).expect("count");
            let settled_total = suite.completion.grant_sub_ticks(1, 0);
            assert!(
                settled_total <= uncapped.saturating_mul(2).saturating_add(count * quantum),
                "n={n}: settled {settled_total} vs uncapped {uncapped}, {count} attempts"
            );
            // Each grant at least doubles the investment, so the attempts are logarithmic in the
            // uncapped cost over the first grant.
            let first = attempts.first().map_or(1, |a| a.0.max(1));
            let doublings = (uncapped / first).max(1).ilog2();
            assert!(
                count <= u64::from(doublings) + 2,
                "n={n}: {count} attempts for {uncapped} over {first}"
            );
        }
    }

    #[test]
    fn completion_attempt_tracks_measured_lp_cost_without_floor_or_ceiling() {
        for n in [4_usize, 16, 64] {
            let km = facility_model(n);
            // Before any LP: an O(nnz) cold-solve estimate, linear in the model size.
            let nnz = u64::try_from(km.total_nnz()).expect("nnz");
            let empty = metrics::Metrics::default();
            assert_eq!(
                adapter::sibling_completion_cap_sub(&km, &empty, None),
                clock::DetClock::work_units_to_sub_ticks(nnz.saturating_mul(64))
            );
            for root_lp in [1_u64, 1_000, 1_000_000, 1_u64 << 33] {
                // Before any node: the measured cold root LP, however small or large; the
                // root phase total alone (a warm re-solve after a restart) does not count.
                let mut m = metrics::Metrics::default();
                m.record_phase(metrics::Phase::RootLp, 7);
                m.merge_lp_cost(lp_cost::LpCostRecord::measured_anchored(
                    root_lp,
                    root_lp,
                    km.total_nnz(),
                ));
                assert_eq!(adapter::warm_resolve_cost_sub(&m), None);
                assert_eq!(adapter::sibling_completion_cap_sub(&km, &m, None), root_lp);
            }
        }
        // After nodes: the mean node-LP solve, without a ceiling.
        let mut delta = metrics::MetricsDelta::new();
        delta.nodes_processed = 4;
        let mut m = metrics::Metrics::default();
        m.merge_delta(&delta);
        m.merge_lp_cost(lp_cost::LpCostRecord::measured_anchored(
            1_000_000, 1_000_000, 1,
        ));
        m.record_phase(metrics::Phase::NodeLp, 4_000);
        assert_eq!(adapter::warm_resolve_cost_sub(&m), Some(1_000));
        m.record_phase(metrics::Phase::NodeLp, 1_u64 << 40);
        let km = facility_model(4);
        assert_eq!(
            adapter::sibling_completion_cap_sub(&km, &m, None),
            (4_000_u64 + (1_u64 << 40)) / 4
        );
    }

    #[test]
    fn lock_fixing_submip_budget_is_reserved_only_for_its_qualifying_pre_lp_partial() {
        // The completion before the sub-MIP must leave it the same budget it then receives.
        let suite = super::HeurSuite::new(
            policy::HeurPolicy::default(),
            policy::LpBridgePolicy::default(),
        );
        let m = metrics::Metrics::default();
        for n in [4_usize, 16, 64] {
            let km = facility_model(n);
            let gate = super::HeurSuite::lock_fixing_submip_min_sub(&km);
            let ids: Vec<_> = km.columns().iter().map(|c| c.id).collect();
            let partial = |fixed: usize| adapter::LockFixingPartialFixing {
                seed: None,
                fixed: ids.iter().take(fixed).map(|&c| (c, 0_i64)).collect(),
                free_integers: n,
            };
            let raw = adapter::pre_lp_fixing_submip_cap_sub(&km, &suite.heur_policy.submip);
            for (stage_budget, spent) in [(None, 0_u64), (Some(raw * 2), raw), (Some(gate), 1)] {
                let req = |stage| super::SuiteStageRequest {
                    stage,
                    model: &km,
                    relaxation: None,
                    structure: None,
                    regime: regime::SearchRegime::default(),
                    metrics: &m,
                    stage_budget_sub_ticks: stage_budget,
                    cancel: None,
                    selected_rules: None,
                    active_slot: 0,
                    sub_presolver: None,
                };
                let half = partial(n.div_ceil(2));
                let pre = req(heur::ExecutionStage::PreLp);
                let lock = heur::RuleFamily::LockFixing;
                let got = suite.lock_fixing_submip_budget(&pre, lock, Some(&half), spent);
                let avail = stage_budget.map_or(raw, |sb| raw.min(sb.saturating_sub(spent)));
                assert_eq!(got, (avail >= gate).then_some(avail), "n = {n}");
                let root = req(heur::ExecutionStage::Root);
                assert_eq!(
                    suite.lock_fixing_submip_budget(&root, lock, Some(&half), spent),
                    None
                );
                let rounding = heur::RuleFamily::Rounding;
                assert_eq!(
                    suite.lock_fixing_submip_budget(&pre, rounding, Some(&half), spent),
                    None
                );
                let few = partial(n / 2 - 1);
                assert_eq!(
                    suite.lock_fixing_submip_budget(&pre, lock, Some(&few), spent),
                    None
                );
            }
        }
    }

    #[test]
    fn parametric_continuity_no_arbitrary_wu_cliffs_and_nonzero_improvement_ppm() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let big_cap = wu(8_388_608);

        // Scaling ladder past historical 131_072 / 524_288 / 2_097_152 WU cliffs:
        // inline completion cap grows monotonically without hitting a hidden constant plateau.
        let mut prev_cap = 0_u64;
        for &nnz in &[256_usize, 4_096, 32_768, 131_072] {
            let cap = super::adapter::inline_completion_cap_sub(nnz, nnz, big_cap, None);
            assert!(
                cap > prev_cap,
                "nnz={nnz}: completion cap stalled at {cap} <= {prev_cap}"
            );
            prev_cap = cap;
        }
        assert_eq!(
            super::adapter::inline_completion_cap_sub(131_072, 131_072, big_cap, None),
            wu(131_072 * 32)
        );

        // Nonzero improvement_ppm across tiny and large objective improvements.
        let best_big = milp_exact::number::Rational::from(100_i64);
        let better_tiny = milp_exact::number::Rational::new(99_999, 1_000).expect("rational");
        assert!(super::scheduler::compute_improvement_ppm(Some(&best_big), &better_tiny, None) > 0);
        let better_big = milp_exact::number::Rational::from(50_i64);
        assert_eq!(
            super::scheduler::compute_improvement_ppm(Some(&best_big), &better_big, None),
            500_000
        );
        assert_eq!(
            super::scheduler::compute_improvement_ppm(Some(&best_big), &best_big, None),
            0
        );
    }

    #[test]
    fn disabled_feasibility_pump_skips_rule_inputs_ready_without_recording_miss() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut hp = policy::HeurPolicy::default();
        hp.dive_and_pump.feasibility_pump_enabled = policy::Switch::Off;
        let mut suite = super::HeurSuite::new(hp, policy::LpBridgePolicy::default());
        let rel = space::Relaxed::new(vec![0.5, 0.5]);
        let m = metrics::Metrics::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let found = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    regime: regime::SearchRegime::default(),
                    metrics: &m,
                    stage_budget_sub_ticks: None,
                    cancel: None,
                    selected_rules: Some(&[heur::RuleFamily::FeasibilityPump]),
                    active_slot: 0,
                    sub_presolver: None,
                },
                &mut clk,
            )
            .expect("pump off ok");
        assert!(found.is_empty());
        assert_eq!(
            suite
                .scheduler
                .account(heur::RuleFamily::FeasibilityPump)
                .calls,
            0
        );
    }

    #[test]
    fn post_incumbent_cutoff_jump_runs_below_five_percent_gap_without_step_cutoff() {
        let mut b = problem::builder::Builder::new();
        let x: Vec<_> = (0..4).map(|_| b.add_binary().expect("b")).collect();
        b.add_linear(
            x.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        let obj: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(100 + i).unwrap_or(100)))
            .collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut suite = super::HeurSuite::new(
            policy::HeurPolicy::default(),
            policy::LpBridgePolicy::default(),
        );
        let rel = space::Relaxed::new(vec![1.0, 0.5, 0.5, 0.0]);
        let m = metrics::Metrics::default();
        // ~2% open relative gap (UB=204, LB=200): previously blocked by hardcoded 5% step cutoff.
        let r_tight = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(204.0),
            Some(1),
            Some(200.0),
            &m,
            0,
            regime::RegimeConfig::default(),
        );
        assert!(!r_tight.is_gap_closed());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let _ = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    regime: r_tight,
                    metrics: &m,
                    stage_budget_sub_ticks: None,
                    cancel: None,
                    selected_rules: Some(&[heur::RuleFamily::Rounding]),
                    active_slot: 0,
                    sub_presolver: None,
                },
                &mut clk,
            )
            .expect("root ok");
        assert!(
            suite.scheduler.account(heur::RuleFamily::CutoffJump).calls > 0,
            "post-incumbent CutoffJump must run smoothly below 5% open gap"
        );
    }
}
