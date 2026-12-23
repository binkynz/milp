//! Pre-LP primal pipeline (`BeforeLpGate`) run before the root LP while no incumbent exists.
//!
//! The gate first propagates the root domains to collect implied integer fixings (and to
//! detect infeasibility), then runs a fixed canonical sequence of primal stages:
//!
//! 1. [`PreLpStage::BoxRepair`]: cheap box/lock rounding points (one-opt interval repair is
//!    skipped before the root LP, see [`EarlyStageScope`]);
//! 2. [`PreLpStage::FixPropagate`]: fix-and-propagate along several priority orders with
//!    a partial-fixing sub-MIP (implication-graph fixing is left to the root suite, see
//!    [`EarlyStageScope`]), each order drawing at most one priced fixing pass from the job
//!    budget;
//! 3. [`PreLpStage::Constructive`]: rapid clique/cover depth-first search (LP-guided
//!    set-cover construction and shift-and-propagate are left to the root suite once duals
//!    and fractionalities exist, see [`EarlyStageScope`]);
//! 4. [`PreLpStage::WalkRepair`]: weighted-violation jump/walk local search.
//!
//! The sequential phase stops at the first verified incumbent. Every stage owns its own
//! size-relative limit ([`policy::PreLpStageLimit`], affine in nonzeros and integer
//! columns), and [`policy::BeforeLpGatePolicy::total_work_cap`] bounds the combined pre-LP
//! pipeline in deterministic model-local work units. Whenever the unscaled early stages
//! (root propagation, box repair, fix-and-propagate, and constructive search) exceed `88%`
//! of that ceiling, they scale proportionally into that `88%` share (bounded above by each
//! stage's own model-local limit) while keeping root propagation within `1/8` of it;
//! execution reserves the remaining `12%` floor for [`PreLpStage::WalkRepair`] (passing any
//! unused early slack forward) so neither early stages nor the root LP are starved on large-nonzero models. Each stage distributes its limit
//! evenly across its jobs and charges honestly to the deterministic clock; the optional root
//! stage cap (a policy constant) combines with the model-local ceiling to bound the whole
//! pre-LP pipeline without shaping by remaining global work. The global work limit never
//! sizes a stage or a job: it only acts as a stop frame around each job (invisible to the
//! job's planning, see `clock::DetClock::push_stop_frame_sub_ticks`) and as a check after
//! each job in canonical order. Everything the pipeline emits before the limit is therefore
//! identical under any larger limit (strict prefix determinism).
//!
//! With several workers, the jobs of one stage run concurrently from the same stage-start
//! seed, merge at a barrier in canonical job order, and the global clock advances by the
//! sum of all worker deltas, so no worker effort is discarded. Every job receives the same
//! budget, frame cap (fixed at stage start from an even split of the hard limit), and inputs
//! as in the sequential schedule, and its clock (hence its random streams) is keyed by the
//! canonical job index rather than the executing thread. Verification walks jobs in the same
//! canonical order, so one and many workers accept the same incumbent.
//!
//! Stage design follows Berthold (2014), *Primal Heuristics in Mixed Integer Programming*,
//! Springer, and Achterberg (2007), *Constraint Integer Programming*, PhD thesis, TU Berlin.

use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, util};
use milp_exact::number;
use milp_heur::{self as heur, adapter, scheduler};
use milp_model::kernel::{metrics, propagation, trail};
use milp_model::{ablation, policy};

use crate::branch::state;
use crate::{self as search};

mod job;
mod stage;

/// Share of [`policy::BeforeLpGatePolicy::total_work_cap`] available to the combined early
/// stages (root propagation, box repair, fix-and-propagate, and constructive search); the
/// remaining `12%` is reserved as a guaranteed floor for [`PreLpStage::WalkRepair`].
const EARLY_CAP_PERCENT: u64 = 88;

const fn early_stage_cap_sub_ticks(total_cap_sub_ticks: u64) -> u64 {
    let scaled = total_cap_sub_ticks.saturating_mul(EARLY_CAP_PERCENT) / 100;
    if scaled > 0 { scaled } else { 1 }
}

/// Canonical pre-LP primal stages, executed in declaration order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum PreLpStage {
    /// Box/lock rounding points with one-opt interval repair.
    BoxRepair,
    /// Fix-and-propagate along priority orders plus implication-graph fixing.
    FixPropagate,
    /// Rapid clique/cover search, set-cover construction, and shift-and-propagate.
    Constructive,
    /// Weighted-violation jump/walk repair.
    WalkRepair,
}

impl PreLpStage {
    /// Every stage in canonical execution order.
    pub(crate) const CANONICAL: [Self; 4] = [
        Self::BoxRepair,
        Self::FixPropagate,
        Self::Constructive,
        Self::WalkRepair,
    ];

    /// Jobs (one rule family each) of this stage in canonical job order.
    pub(crate) const fn jobs(self) -> &'static [heur::RuleFamily] {
        match self {
            Self::BoxRepair => &[heur::RuleFamily::Rounding, heur::RuleFamily::IntervalSweep],
            Self::FixPropagate => &[heur::RuleFamily::LockFixing, heur::RuleFamily::DepGraph],
            Self::Constructive => &[
                heur::RuleFamily::RapidClique,
                heur::RuleFamily::SetCover,
                heur::RuleFamily::Shift,
            ],
            Self::WalkRepair => &[heur::RuleFamily::FeasibilityJump],
        }
    }

    const fn limit(self, gate_policy: &policy::BeforeLpGatePolicy) -> policy::PreLpStageLimit {
        match self {
            Self::BoxRepair => gate_policy.box_repair,
            Self::FixPropagate => gate_policy.fix_propagate,
            Self::Constructive => gate_policy.constructive,
            Self::WalkRepair => gate_policy.walk_repair,
        }
    }
    /// Weight of this early stage when proportional clipping to `early_stages_cap` engages.
    ///
    /// Prioritizes fast O(nnz) rounding/repair over expensive constructive search so compact
    /// pre-LP caps do not starve cheap rounding hits.
    const fn early_clip_weight(self) -> u64 {
        match self {
            Self::BoxRepair => 10,
            Self::FixPropagate => 7,
            Self::Constructive => 7,
            Self::WalkRepair => 1,
        }
    }
}

/// Size-relative work limit assigned to one stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PreLpStagePlan {
    pub(crate) stage: PreLpStage,
    pub(crate) limit_sub_ticks: u64,
}

impl PreLpStagePlan {
    /// Fractional `(numerator, denominator)` share of the stage budget per job.
    pub(crate) fn job_weight_fraction(self) -> (u64, u64) {
        let jobs = self.stage.jobs().len();
        (1, u64::try_from(jobs).unwrap_or(1).max(1))
    }

    /// Job-specific share of the stage limit using [`Self::job_weight_fraction`].
    pub(crate) fn job_budget_for_index(self) -> u64 {
        let (num, den) = self.job_weight_fraction();
        (self.limit_sub_ticks.saturating_mul(num) / den).max(1)
    }
}

/// Complete pre-LP schedule computed by [`BeforeLpGate::decide`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PreLpPlan {
    pub(crate) propagation_sub_ticks: u64,
    pub(crate) total_cap_sub_ticks: u64,
    pub(crate) stages: [PreLpStagePlan; 4],
    pub(crate) early_scope: EarlyStageScope,
    pub(crate) race_workers: usize,
}

/// Execution mode for [`BeforeLpGate`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum BeforeLpMode {
    /// Execute all four canonical stages including [`PreLpStage::WalkRepair`].
    #[default]
    Full,
    /// Execute only early stages (`BoxRepair`, `FixPropagate`, `Constructive`) and
    /// return any remaining model-local [`PreLpStage::WalkRepair`] budget in
    /// [`BeforeLpOutcome::deferred_walk`] so the root LP can run first.
    EarlyOnly,
}

/// Early-stage rules a pre-LP plan runs before the root LP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EarlyStageScope {
    /// Every early-stage rule (also used for deferred walk repair and scope tests).
    All,
    /// Core pre-LP rules only, omitting low-yield passes before the opening LP.
    ///
    /// Set-cover construction and shift-and-propagate are LP-guided and rerun in the root
    /// suite once duals and fractionalities exist; implication-graph fixing also reruns in
    /// the root suite. Interval sweep is omitted before the root LP. Skipping these rules
    /// does not enlarge sibling stage-job shares (each job's share still divides by the
    /// stage's full job count); instead, the saved work flows to the root LP and to the
    /// deferred walk budget (capped by remaining slack).
    CoreOnly,
}

impl EarlyStageScope {
    /// Whether `rule` runs before the root LP.
    pub(crate) const fn admits(self, rule: heur::RuleFamily) -> bool {
        match self {
            Self::All => true,
            Self::CoreOnly => !matches!(
                rule,
                heur::RuleFamily::SetCover
                    | heur::RuleFamily::Shift
                    | heur::RuleFamily::IntervalSweep
                    | heur::RuleFamily::DepGraph
            ),
        }
    }
}

/// Model-local budget for a deferred [`PreLpStage::WalkRepair`] pass after the root LP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeferredWalkPlan {
    /// Stage plan for [`PreLpStage::WalkRepair`], bounded by the remaining outer cap.
    pub(crate) stage_plan: PreLpStagePlan,
    /// Unused outer pre-LP budget slack remaining after the early stages finished.
    pub(crate) remaining_slack_sub_ticks: u64,
}

impl DeferredWalkPlan {
    /// Effective budget cap for executing the deferred walk repair pass.
    pub(crate) fn budget_sub_ticks(self) -> u64 {
        self.stage_plan
            .limit_sub_ticks
            .min(self.remaining_slack_sub_ticks)
            .max(1)
    }
}

/// Decision returned by [`BeforeLpGate::decide`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GateDecision {
    /// Skip the pre-LP pipeline (disabled, no integer columns, or incumbent present).
    Skip,
    /// Execute propagation and the staged primal pipeline under the given plan.
    Run(PreLpPlan),
}

/// Output accumulated from [`BeforeLpGate::execute_mode`].
pub(crate) struct BeforeLpOutcome {
    pub(crate) best_candidate: Option<search::IncumbentRecord>,
    pub(crate) heur_delta: scheduler::SchedulerDelta,
    pub(crate) delta: metrics::MetricsDelta,
    pub(crate) implied_fixings: Vec<(problem::column::Id, domain::Side, i64)>,
    pub(crate) proved_infeasible: bool,
    pub(crate) pre_lp_seed: Option<Vec<i64>>,
    pub(crate) root_prop: Option<Arc<heur::RootPropagationSnapshot>>,
    pub(crate) deferred_walk: Option<DeferredWalkPlan>,
}

impl BeforeLpOutcome {
    fn empty(
        heur_delta: scheduler::SchedulerDelta,
        delta: metrics::MetricsDelta,
        implied_fixings: Vec<(problem::column::Id, domain::Side, i64)>,
    ) -> Self {
        Self {
            best_candidate: None,
            heur_delta,
            delta,
            implied_fixings,
            proved_infeasible: false,
            pre_lp_seed: None,
            root_prop: None,
            deferred_walk: None,
        }
    }
}

/// Bundled inputs executing [`BeforeLpGate::execute_mode`] cleanly.
pub(crate) struct BeforeLpExecRequest<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) execution: &'a exec::Execution,
    pub(crate) decision: GateDecision,
    pub(crate) exact_held: &'a [number::Rational],
    /// Per-component deterministic ablation overrides applied to pre-LP jobs.
    pub(crate) ablation: &'a ablation::AblationOverrides,
    /// Optional root stage cap bounding the whole pre-LP block (an outer limit frame).
    pub(crate) outer_cap_sub_ticks: Option<u64>,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Bundled inputs for [`BeforeLpGate::execute_deferred_walk`].
pub(crate) struct DeferredWalkExecRequest<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) execution: &'a exec::Execution,
    pub(crate) deferred: DeferredWalkPlan,
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) pre_lp_seed: Option<&'a [i64]>,
    pub(crate) exact_held: &'a [number::Rational],
    pub(crate) ablation: &'a ablation::AblationOverrides,
    pub(crate) outer_cap_sub_ticks: Option<u64>,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Deterministic controller deciding and executing the pre-LP primal pipeline.
pub(crate) struct BeforeLpGate;

impl BeforeLpGate {
    /// Decides whether the pre-LP pipeline runs and sizes each stage from the model size.
    pub(crate) fn decide(
        gate_policy: &policy::BeforeLpGatePolicy,
        heur_policy: &policy::HeurPolicy,
        km: &milp_model::kernel::model::Model,
        has_incumbent: bool,
        available_workers: usize,
    ) -> GateDecision {
        if heur_policy.enabled.is_off() || gate_policy.enabled.is_off() {
            return GateDecision::Skip;
        }
        if gate_policy.skip_when_incumbent_present.is_on() && has_incumbent {
            return GateDecision::Skip;
        }
        // Exact integer count (not the per-mille density, which rounds a handful of integer
        // columns in a large continuous model down to zero).
        let integers = util::sat_u64(km.num_integer_cols());
        if integers == 0 {
            return GateDecision::Skip;
        }

        let nnz = util::sat_u64(km.total_nnz());
        let raw_prop = gate_policy.propagation.sub_ticks(nnz, integers).max(1);
        let raw_stage_sum = PreLpStage::CANONICAL
            .iter()
            .map(|stage| stage.limit(gate_policy).sub_ticks(nnz, integers).max(1))
            .fold(0_u64, u64::saturating_add);
        let policy_cap_sub_ticks = gate_policy.total_work_cap.sub_ticks().max(1);
        let early_cap_sub_ticks = early_stage_cap_sub_ticks(policy_cap_sub_ticks);
        let early_stages = [
            PreLpStage::BoxRepair,
            PreLpStage::FixPropagate,
            PreLpStage::Constructive,
        ];
        let raw_weighted_early_sum = early_stages
            .into_iter()
            .map(|s| {
                s.limit(gate_policy)
                    .sub_ticks(nnz, integers)
                    .max(1)
                    .saturating_mul(s.early_clip_weight())
            })
            .fold(0_u64, u64::saturating_add);
        let raw_early_stages = early_stages
            .into_iter()
            .map(|s| s.limit(gate_policy).sub_ticks(nnz, integers).max(1))
            .fold(0_u64, u64::saturating_add);
        let raw_early_sum = raw_prop.saturating_add(raw_early_stages);
        let raw_walk = PreLpStage::WalkRepair
            .limit(gate_policy)
            .sub_ticks(nnz, integers)
            .max(1);
        let raw_sum = raw_prop.saturating_add(raw_stage_sum);
        let headroom_allowance = if km.has_continuous_columns() {
            clock::DetClock::work_units_to_sub_ticks(adapter::SIBLING_COMPLETION_MIN_WU)
                .saturating_mul(2)
        } else {
            0
        };
        let total_cap_sub_ticks = raw_sum
            .saturating_add(headroom_allowance)
            .min(policy_cap_sub_ticks)
            .max(1);
        let propagation_sub_ticks = if raw_early_sum <= early_cap_sub_ticks {
            raw_prop
        } else {
            raw_prop.min((early_cap_sub_ticks / 8).max(1))
        };
        let early_stages_cap = early_cap_sub_ticks
            .saturating_sub(propagation_sub_ticks)
            .max(1);
        let stages = PreLpStage::CANONICAL.map(|stage| {
            let raw = stage.limit(gate_policy).sub_ticks(nnz, integers).max(1);
            let limit_sub_ticks = match stage {
                PreLpStage::WalkRepair => raw_walk.min(policy_cap_sub_ticks).max(1),
                PreLpStage::BoxRepair | PreLpStage::FixPropagate | PreLpStage::Constructive => {
                    if raw_early_sum <= early_cap_sub_ticks {
                        raw
                    } else {
                        u64::try_from(
                            u128::from(raw.saturating_mul(stage.early_clip_weight()))
                                .saturating_mul(u128::from(early_stages_cap))
                                / u128::from(raw_weighted_early_sum.max(1)),
                        )
                        .unwrap_or(1)
                        .min(raw)
                        .max(1)
                    }
                }
            };
            PreLpStagePlan {
                stage,
                limit_sub_ticks,
            }
        });
        let race_workers = available_workers
            .min(usize::from(gate_policy.max_race_workers.get()))
            .max(1);

        GateDecision::Run(PreLpPlan {
            propagation_sub_ticks,
            total_cap_sub_ticks,
            stages,
            early_scope: EarlyStageScope::CoreOnly,
            race_workers,
        })
    }

    /// Executes propagation and either the full pipeline or only the early stages,
    /// returning any remaining model-local [`PreLpStage::WalkRepair`] budget in
    /// [`BeforeLpOutcome::deferred_walk`] when `mode` is [`BeforeLpMode::EarlyOnly`].
    pub(crate) fn execute_mode(
        req: BeforeLpExecRequest<'_>,
        mode: BeforeLpMode,
        global_clock: &mut clock::GlobalClock,
    ) -> Result<BeforeLpOutcome, search::SearchError> {
        let mip_policy = req.mip_policy;
        let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        heur_scheduler.set_ablation_overrides(req.ablation.clone());
        let mut heur_delta = scheduler::SchedulerDelta::new();
        let mut delta = metrics::MetricsDelta::new();
        let km = &req.ctx.problems.kernel_model;
        let structure = &req.ctx.problems.structure;
        let cancel = req.cancel;
        let GateDecision::Run(plan) = req.decision else {
            return Ok(BeforeLpOutcome::empty(heur_delta, delta, Vec::new()));
        };
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(BeforeLpOutcome::empty(heur_delta, delta, Vec::new()));
        }

        let mut main_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let t0 = main_clk.spent_sub_ticks();
        let mut root_trail = trail::Trail::from_model(km);
        let mut prop = propagation::Propagation::new(Arc::clone(km));
        main_clk.record(
            clock::CounterFamily::Scan,
            prop.setup_ops()
                .saturating_add(heur::verify::trail_setup_ops(km, None)),
        );
        let effective_outer_cap = Some(
            req.outer_cap_sub_ticks
                .map_or(plan.total_cap_sub_ticks, |cap| {
                    cap.min(plan.total_cap_sub_ticks)
                }),
        );
        let prop_cap = stage::clip_to_budget(
            plan.propagation_sub_ticks,
            stage::outer_remaining(effective_outer_cap, main_clk.spent_sub_ticks()),
        );
        let (prop_res, implied_fixings) = {
            let mut frame = main_clk.push_bounded_frame_sub_ticks(
                prop_cap,
                search::remaining_work_sub_ticks(mip_policy, global_clock),
            );
            let out = prop.propagate(
                &mut root_trail,
                structure,
                req.ctx.objective.active_level,
                None,
                frame.clock_mut(),
            );
            let _ = frame.finish();
            let mut fixings = Vec::new();
            match out {
                propagation::PropagateOutcome::Consistent { .. }
                | propagation::PropagateOutcome::BudgetExpired { .. } => {
                    let entries = root_trail.entries();
                    main_clk.record_scan(entries.len());
                    for entry in entries {
                        if let Some(col_spec) = km.columns().get(entry.column.slot())
                            && col_spec.integrality == problem::column::Integrality::Integer
                        {
                            fixings.push((entry.column, entry.side, entry.applied));
                        }
                    }
                }
                propagation::PropagateOutcome::Conflict { .. } => {}
                propagation::PropagateOutcome::Invariant(_) => {}
            }
            delta.record_phase_elapsed(metrics::Phase::PropagationConflict, t0, &main_clk);
            (out, fixings)
        };
        let mut pipeline_spent = main_clk.spent_sub_ticks();
        global_clock.absorb(&mut main_clk);
        let root_prop = match prop_res {
            propagation::PropagateOutcome::Invariant(err) => {
                return Err(search::SearchError::Invariant { detail: err });
            }
            propagation::PropagateOutcome::Conflict { .. } => {
                return Ok(BeforeLpOutcome {
                    proved_infeasible: true,
                    ..BeforeLpOutcome::empty(heur_delta, delta, Vec::new())
                });
            }
            propagation::PropagateOutcome::Consistent { .. } => Some(Arc::new(
                heur::RootPropagationSnapshot::new(root_trail, prop, req.ctx.objective.active_slot),
            )),
            propagation::PropagateOutcome::BudgetExpired { .. } => None,
        };
        if mip_policy.heur.enabled.is_off() {
            return Ok(BeforeLpOutcome {
                root_prop,
                ..BeforeLpOutcome::empty(heur_delta, delta, implied_fixings)
            });
        }

        let mut seed: Option<Arc<[i64]>> = None;
        let mut heur_manager = heur::manager::HeurManager::from_heur_policy(&mip_policy.heur);
        let mut gate_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        gate_clk.charge_sub_ticks(pipeline_spent);
        let walk_floor_sub_ticks = plan
            .total_cap_sub_ticks
            .saturating_sub(early_stage_cap_sub_ticks(plan.total_cap_sub_ticks));
        let mut stopped_by_limit = false;
        for (stage_idx, stage_plan) in plan.stages.into_iter().enumerate() {
            if mode == BeforeLpMode::EarlyOnly && stage_plan.stage == PreLpStage::WalkRepair {
                continue;
            }
            if let clock::CheckOutcome::Stop(_) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                stopped_by_limit = true;
                break;
            }
            if stage::outer_remaining(effective_outer_cap, pipeline_spent) == Some(0) {
                break;
            }
            let later_reserved_sub_ticks =
                plan.stages
                    .get(stage_idx.saturating_add(1)..)
                    .map_or(0, |rest| {
                        rest.iter()
                            .map(|s| match s.stage {
                                PreLpStage::WalkRepair => {
                                    s.limit_sub_ticks.min(walk_floor_sub_ticks)
                                }
                                _ => s.limit_sub_ticks,
                            })
                            .fold(0_u64, u64::saturating_add)
                    });
            let stage_req = stage::StageRunRequest {
                ctx: req.ctx,
                early_scope: plan.early_scope,
                mip_policy,
                execution: req.execution,
                race_workers: plan.race_workers,
                stage_plan,
                later_reserved_sub_ticks,
                seed: seed.clone(),
                root_prop: root_prop.as_ref(),
                outer_cap_sub_ticks: effective_outer_cap,
                exact_held: req.exact_held,
                cancel,
            };
            let stage_out = stage::run_stage(
                stage_req,
                global_clock,
                (
                    &mut heur_scheduler,
                    &mut heur_manager,
                    &mut gate_clk,
                    &mut heur_delta,
                    &mut delta,
                    &mut pipeline_spent,
                ),
            )?;
            if stage_out.seed.is_some() {
                seed = stage_out.seed;
            }
            if let Some(best) = stage_out.incumbent {
                return Ok(BeforeLpOutcome {
                    best_candidate: Some(best),
                    root_prop,
                    ..BeforeLpOutcome::empty(heur_delta, delta, implied_fixings)
                });
            }
            if let clock::CheckOutcome::Stop(_) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                stopped_by_limit = true;
                break;
            }
        }

        let deferred_walk = if mode == BeforeLpMode::EarlyOnly && !stopped_by_limit {
            let remaining_slack =
                stage::outer_remaining(effective_outer_cap, pipeline_spent).unwrap_or(0);
            if remaining_slack > 0 {
                plan.stages
                    .iter()
                    .copied()
                    .find(|s| s.stage == PreLpStage::WalkRepair)
                    .map(|walk_plan| DeferredWalkPlan {
                        stage_plan: walk_plan,
                        remaining_slack_sub_ticks: remaining_slack,
                    })
            } else {
                None
            }
        } else {
            None
        };

        Ok(BeforeLpOutcome {
            pre_lp_seed: seed.map(|s| s.to_vec()),
            root_prop,
            deferred_walk,
            ..BeforeLpOutcome::empty(heur_delta, delta, implied_fixings)
        })
    }

    /// Executes a deferred [`PreLpStage::WalkRepair`] stage plan after the root LP has
    /// run, using the exact same model-local budget, `pre_lp_seed`, and propagation
    /// snapshot as [`BeforeLpMode::Full`] without peeking at remaining global work.
    pub(crate) fn execute_deferred_walk(
        req: DeferredWalkExecRequest<'_>,
        global_clock: &mut clock::GlobalClock,
    ) -> Result<BeforeLpOutcome, search::SearchError> {
        let mip_policy = req.mip_policy;
        let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        heur_scheduler.set_ablation_overrides(req.ablation.clone());
        let mut heur_delta = scheduler::SchedulerDelta::new();
        let mut delta = metrics::MetricsDelta::new();
        if mip_policy.heur.enabled.is_off()
            || clock::CancelToken::any_cancelled(req.cancel)
            || req.outer_cap_sub_ticks == Some(0)
            || req.deferred.remaining_slack_sub_ticks == 0
        {
            return Ok(BeforeLpOutcome::empty(heur_delta, delta, Vec::new()));
        }
        let budget = req.deferred.budget_sub_ticks();
        let effective_outer_cap = Some(req.outer_cap_sub_ticks.map_or(budget, |c| c.min(budget)));
        let stage_plan = req.deferred.stage_plan;
        let seed_arc = req.pre_lp_seed.map(Arc::from);
        let mut heur_manager = heur::manager::HeurManager::from_heur_policy(&mip_policy.heur);
        let mut gate_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut pipeline_spent = 0_u64;
        let stage_out = stage::run_stage(
            stage::StageRunRequest {
                ctx: req.ctx,
                early_scope: EarlyStageScope::All,
                mip_policy,
                execution: req.execution,
                race_workers: 1,
                stage_plan,
                later_reserved_sub_ticks: 0,
                seed: seed_arc,
                root_prop: req.root_prop,
                outer_cap_sub_ticks: effective_outer_cap,
                exact_held: req.exact_held,
                cancel: req.cancel,
            },
            global_clock,
            (
                &mut heur_scheduler,
                &mut heur_manager,
                &mut gate_clk,
                &mut heur_delta,
                &mut delta,
                &mut pipeline_spent,
            ),
        )?;
        Ok(BeforeLpOutcome {
            best_candidate: stage_out.incumbent,
            pre_lp_seed: stage_out.seed.map(|s| s.to_vec()),
            ..BeforeLpOutcome::empty(heur_delta, delta, Vec::new())
        })
    }
}

#[cfg(test)]
mod tests;
