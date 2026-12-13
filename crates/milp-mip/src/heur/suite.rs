//! Portfolio orchestration, [`heur::PrimalHeuristic`] adapters, and stage
//! scheduling unifying all 25 rule families across `PreLp`, `Root`, `Tree`,
//! and `Polish` execution phases.

use std::sync::Arc;

use milp_core::{clock, problem, space};

use crate::heur::{
    dep_graph, dive, interval_sweep, ledger, lock_fixing, neighborhood, polish, pump, rapid_clique,
    rounding, set_cover, shift, submip, verify, walk_sat,
};
use crate::kernel::{metrics, model, structure, trail};
use crate::lp_bridge::{basis, direct, session};
use crate::{branch, heur, policy};

struct SharedLpArtifacts<'a> {
    shared_model: Option<&'a Arc<model::Model>>,
    warm_basis: Option<&'a basis::BasisState>,
    lowered: Option<&'a Arc<direct::LoweredModel>>,
    root_point: Option<&'a [f64]>,
    pseudocosts: Option<&'a branch::PseudocostTable>,
    local_boxes: Option<&'a [trail::ColBox]>,
    pre_lp_seed: Option<&'a [i64]>,
    live_lp: Option<&'a mut session::LpSession>,
    root_row_duals: Option<&'a [f64]>,
    lp_cost_hint_sub_ticks: Option<u64>,
    defer_completion: bool,
    active_slot: usize,
}

struct LockFixingPartialFixing {
    seed: Option<Vec<i64>>,
    fixed: Vec<(problem::column::Id, i64)>,
    free_integers: usize,
}

struct AdapterRunResult {
    outcome: heur::HeurOutcome,
    skeletons: Vec<verify::PendingSkeleton>,
    lock_fixing_partial: Option<LockFixingPartialFixing>,
    submip_reach: submip::SubMipReach,
}

#[derive(Clone, Copy, Debug)]
struct HeurClockMark {
    spent_sub_ticks: u64,
    stats: clock::UnweightedStats,
}

impl HeurClockMark {
    fn start(clk: &clock::DetClock) -> Self {
        Self {
            spent_sub_ticks: clk.spent_sub_ticks(),
            stats: clk.stats(),
        }
    }

    fn finish(self, clk: &clock::DetClock) -> (u64, u64) {
        let total = clk.spent_sub_ticks().saturating_sub(self.spent_sub_ticks);
        let diff = clk.stats().diff(&self.stats);
        let mut lp_counts = [0_u64; clock::CounterFamily::COUNT];
        for fam in [
            clock::CounterFamily::Engine,
            clock::CounterFamily::Factorisation,
            clock::CounterFamily::Update,
        ] {
            if let Some(dst) = lp_counts.get_mut(fam.index()) {
                *dst = diff.get(fam);
            }
        }
        let lp_sub_ticks = clk.weights().price(&lp_counts).min(total);

        (total, lp_sub_ticks)
    }
}

pub(crate) const SIBLING_COMPLETION_MIN_WU: u64 = 65_536;

/// Measured cost of one warm re-solve: the mean node LP, or `None` before any node.
pub(crate) fn warm_resolve_cost_sub(metrics: &metrics::Metrics) -> Option<u64> {
    let node_lp = metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    (node_lp > 0)
        .then(|| node_lp.checked_div(metrics.nodes_processed()))
        .flatten()
        .map(|mean| mean.max(1))
}

/// Unified mixed-integer inline completion cap (bounded by `policy_cap_sub`, without
/// hardcoded WU ceilings): `4 * lp_cost_hint` (floored at `min(policy_cap_sub, SIBLING_COMPLETION_MIN_WU)`)
/// when an LP cost hint is known, otherwise `32 * max(nnz, ncols, 1)` WU (floored at `min(policy_cap_sub, 8_192 WU)`).
pub(crate) fn inline_completion_cap_sub(
    nnz: usize,
    ncols: usize,
    policy_cap_sub: u64,
    lp_cost_hint_sub_ticks: Option<u64>,
) -> u64 {
    let policy_cap = policy_cap_sub.max(1);
    if let Some(lp_cost) = lp_cost_hint_sub_ticks.filter(|&h| h > 0) {
        let min_sub =
            clock::DetClock::work_units_to_sub_ticks(SIBLING_COMPLETION_MIN_WU).min(policy_cap);

        lp_cost.saturating_mul(4).clamp(min_sub, policy_cap).max(1)
    } else {
        let scale_wu = u64::try_from(nnz.max(ncols).max(1))
            .unwrap_or(u64::MAX)
            .saturating_mul(32);
        let min_sub = clock::DetClock::work_units_to_sub_ticks(8_192).min(policy_cap);

        clock::DetClock::work_units_to_sub_ticks(scale_wu)
            .clamp(min_sub, policy_cap)
            .max(1)
    }
}

/// Work for one completion attempt: the measured warm re-solve cost, else the measured cold
/// root LP, else the LP cost hint, else an `O(nnz)` cold estimate.
pub(crate) fn sibling_completion_cap_sub(
    km: &model::Model,
    metrics: &metrics::Metrics,
    lp_cost_hint_sub_ticks: Option<u64>,
) -> u64 {
    let cold_seed = clock::DetClock::work_units_to_sub_ticks(
        u64::try_from(km.total_nnz().max(1))
            .unwrap_or(u64::MAX)
            .saturating_mul(64),
    );

    warm_resolve_cost_sub(metrics)
        .or_else(|| metrics.lp_cost().cold_root_sub_ticks(km.total_nnz()))
        .or(lp_cost_hint_sub_ticks.filter(|&h| h > 0))
        .unwrap_or(cold_seed)
        .max(1)
}

/// Policy-bounded sibling completion cap honoring `SIBLING_COMPLETION_MIN_WU` (when unmeasured)
/// and `lp_policy.node_work_cap`.
pub(crate) fn sibling_completion_cap_for_policy(
    km: &model::Model,
    metrics: &metrics::Metrics,
    lp_policy: &policy::LpBridgePolicy,
    lp_cost_hint_sub_ticks: Option<u64>,
) -> u64 {
    let policy_cap = lp_policy.node_work_cap.sub_ticks().max(1);
    let measured = warm_resolve_cost_sub(metrics)
        .or_else(|| metrics.lp_cost().cold_root_sub_ticks(km.total_nnz()))
        .or(lp_cost_hint_sub_ticks.filter(|&h| h > 0));
    if let Some(m) = measured {
        m.min(policy_cap).max(1)
    } else {
        let min_sub =
            clock::DetClock::work_units_to_sub_ticks(SIBLING_COMPLETION_MIN_WU).min(policy_cap);
        sibling_completion_cap_sub(km, metrics, lp_cost_hint_sub_ticks)
            .clamp(min_sub, policy_cap)
            .max(1)
    }
}

pub(crate) fn pre_lp_fixing_submip_cap_sub(
    km: &model::Model,
    submip_policy: &policy::SubMipPolicy,
) -> u64 {
    if submip_policy.enabled.is_off() {
        return 0;
    }
    let nnz_u64 = u64::try_from(km.total_nnz().max(1)).unwrap_or(u64::MAX);
    let raw = clock::DetClock::work_units_to_sub_ticks(nnz_u64.saturating_mul(8).max(8_192));

    raw.min(submip_policy.submip_work_cap.sub_ticks().max(1))
}

fn cap_submip_policy(mut base: policy::HeurPolicy, cap_sub_ticks: u64) -> policy::HeurPolicy {
    let capped_sub = base
        .submip
        .submip_work_cap
        .sub_ticks()
        .min(cap_sub_ticks.max(1));
    base.submip.submip_work_cap = policy::DetBudget::from_sub_ticks(capped_sub);

    base
}

/// Root LNS call cap: twice the root LP, never below one useful call; none before a root LP.
fn root_lns_cap_sub_ticks(root_lp_sub: u64, useful_sub: u64) -> Option<u64> {
    (root_lp_sub > 0).then(|| root_lp_sub.saturating_mul(2).max(useful_sub))
}

/// Per-rule [`heur::PrimalHeuristic`] adapter dispatching any [`ledger::RuleFamily`].
#[derive(Clone, Debug)]
pub struct RuleAdapter {
    rule: ledger::RuleFamily,
    lp_policy: policy::LpBridgePolicy,
}

impl RuleAdapter {
    /// Creates an adapter for `rule` configured with `lp_policy`.
    #[must_use]
    pub const fn new(rule: ledger::RuleFamily, lp_policy: policy::LpBridgePolicy) -> Self {
        Self { rule, lp_policy }
    }

    fn run_with_shared(
        &self,
        st: &structure::Structure,
        pool: &ledger::CandidatePool,
        input: heur::HeurRunInput<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<heur::HeurOutcome, heur::HeurError> {
        self.run_with_basis(
            st,
            pool,
            input,
            SharedLpArtifacts {
                shared_model: None,
                warm_basis: None,
                lowered: None,
                root_point: None,
                pseudocosts: None,
                local_boxes: None,
                pre_lp_seed: None,
                live_lp: None,
                root_row_duals: None,
                lp_cost_hint_sub_ticks: None,
                defer_completion: false,
                active_slot: 0,
            },
            cancel,
            clock,
        )
    }

    fn run_with_basis_outcome(
        &self,
        st: &structure::Structure,
        pool: &ledger::CandidatePool,
        input: heur::HeurRunInput<'_>,
        artifacts: SharedLpArtifacts<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<AdapterRunResult, heur::HeurError> {
        let mut frame = clock.push_frame(input.budget.as_cap());
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            let _ = frame.finish();
            return Ok(AdapterRunResult {
                outcome: heur::HeurOutcome::NoCandidate,
                skeletons: Vec::new(),
                lock_fixing_partial: None,
                submip_reach: submip::SubMipReach::NotRun,
            });
        }

        let inc_f64: Option<Vec<f64>> = input.incumbent.map(|vals| {
            vals.iter()
                .map(|r| crate::heur::verify::rational_to_f64(r).unwrap_or(0.0))
                .collect()
        });
        if let Some(inc) = &inc_f64 {
            // One exact-to-float conversion per incumbent value.
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(inc.len().max(1)).unwrap_or(u64::MAX),
            );
        }
        let warm_hint = artifacts.warm_basis.map(|b| submip::WarmBasisHint {
            basis: b,
            parent_lowered: artifacts.lowered.map(Arc::as_ref),
        });
        let sub_heur_policy = if self.rule.lns_class() == heur::LnsClass::Lns {
            cap_submip_policy(*input.policy, input.budget.sub_ticks())
        } else {
            *input.policy
        };
        let sub_ctx = neighborhood::SubMipContext {
            shared_model: artifacts.shared_model,
            structure: Some(st),
            warm_basis: warm_hint,
            local_boxes: artifacts.local_boxes,
            heur_policy: &sub_heur_policy,
            lp_policy: &self.lp_policy,
            active_slot: artifacts.active_slot,
        };
        let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();
        let mut lock_fixing_partial: Option<LockFixingPartialFixing> = None;
        let mut submip_reach = submip::SubMipReach::NotRun;

        let frame_budget = Some(input.budget.as_cap().sub_ticks());
        let cand = match self.rule {
            ledger::RuleFamily::Rounding => {
                match rounding::run_rounding_in_suite(
                    input.model,
                    Some(st),
                    input.relaxation,
                    &self.lp_policy,
                    rounding::RoundingSuiteOpts {
                        shared_model: artifacts.shared_model,
                        stage: input.stage,
                        local_boxes: artifacts.local_boxes,
                        frame_budget_sub_ticks: frame_budget,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::RuleOutcome::Candidate(c) => Some(c),
                    verify::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::RuleOutcome::None => None,
                }
            }
            ledger::RuleFamily::LockFixing => {
                let lf = lock_fixing::run_lock_fixing_in_suite(
                    input.model,
                    Some(st),
                    &self.lp_policy,
                    lock_fixing::LockFixingSuiteOpts {
                        shared_model: artifacts.shared_model,
                        local_boxes: artifacts.local_boxes,
                        frame_budget_sub_ticks: frame_budget,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    cancel,
                    frame.clock_mut(),
                )?;
                if lf.candidate.is_none() && !lf.skeletons.is_empty() {
                    skeletons = lf.skeletons;
                }
                if lf.candidate.is_none()
                    && (lf.partial.is_some()
                        || (lf.free_integers > 0
                            && lf.fixed.len().saturating_mul(2) >= lf.free_integers))
                {
                    lock_fixing_partial = Some(LockFixingPartialFixing {
                        seed: lf.partial,
                        fixed: lf.fixed,
                        free_integers: lf.free_integers,
                    });
                }
                lf.candidate
            }
            ledger::RuleFamily::Shift => {
                match shift::run_shift_in_suite(
                    input.model,
                    Some(st),
                    input.relaxation,
                    &self.lp_policy,
                    shift::ShiftSuiteOpts {
                        cfg: shift::ShiftConfig::default().with_frame_budget(frame_budget),
                        shared_model: artifacts.shared_model,
                        local_boxes: artifacts.local_boxes,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::RuleOutcome::Candidate(c) => Some(c),
                    verify::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::RuleOutcome::None => None,
                }
            }
            ledger::RuleFamily::DepGraph => {
                match dep_graph::run_dep_graph_in_suite(
                    input.model,
                    Some(st),
                    &self.lp_policy,
                    dep_graph::DepGraphSuiteOpts {
                        cfg: dep_graph::DepGraphConfig::default(),
                        shared_model: artifacts.shared_model,
                        local_boxes: artifacts.local_boxes,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::RuleOutcome::Candidate(c) => Some(c),
                    verify::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::RuleOutcome::None => None,
                }
            }
            ledger::RuleFamily::RapidClique => {
                match rapid_clique::run_rapid_clique_in_suite(
                    input.model,
                    Some(st),
                    &self.lp_policy,
                    rapid_clique::RapidCliqueSuiteOpts {
                        cfg: rapid_clique::RapidCliqueConfig::default(),
                        shared_model: artifacts.shared_model,
                        local_boxes: artifacts.local_boxes,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::RuleOutcome::Candidate(c) => Some(c),
                    verify::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::RuleOutcome::None => None,
                }
            }
            ledger::RuleFamily::IntervalSweep => interval_sweep::run_interval_sweep_in_suite(
                input.model,
                Some(st),
                input.relaxation,
                &self.lp_policy,
                interval_sweep::IntervalSweepSuiteOpts {
                    cfg: interval_sweep::IntervalSweepConfig::default(),
                    shared_model: artifacts.shared_model,
                    active_slot: artifacts.active_slot,
                },
                cancel,
                frame.clock_mut(),
            )?,
            ledger::RuleFamily::SetCover => {
                match set_cover::run_set_cover_in_suite(
                    input.model,
                    Some(st),
                    input.relaxation,
                    &self.lp_policy,
                    set_cover::SetCoverSuiteOpts {
                        cfg: set_cover::SetCoverConfig::default(),
                        shared_model: artifacts.shared_model,
                        local_boxes: artifacts.local_boxes,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                        row_duals: artifacts.root_row_duals,
                    },
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::RuleOutcome::Candidate(c) => Some(c),
                    verify::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::RuleOutcome::None => None,
                }
            }
            ledger::RuleFamily::FeasibilityJump => {
                let jump_opts = walk_sat::WalkSatSuiteOpts {
                    cfg: walk_sat::WalkSatConfig::default()
                        .with_frame_budget(frame_budget)
                        .with_lp_cost_hint(artifacts.lp_cost_hint_sub_ticks),
                    local_boxes: artifacts.local_boxes,
                    defer_completion: artifacts.defer_completion,
                    active_slot: artifacts.active_slot,
                };
                let outcome = if input.stage == heur::ExecutionStage::PreLp
                    && input.relaxation.is_none()
                    && let Some(seed) = artifacts.pre_lp_seed
                {
                    walk_sat::run_walk_sat_from_seed_in_suite(
                        input.model,
                        Some(st),
                        seed.to_vec(),
                        &self.lp_policy,
                        jump_opts,
                        cancel,
                        frame.clock_mut(),
                    )?
                } else {
                    walk_sat::run_walk_sat_in_suite(
                        input.model,
                        Some(st),
                        input.relaxation,
                        &self.lp_policy,
                        jump_opts,
                        cancel,
                        frame.clock_mut(),
                    )?
                };
                match outcome {
                    verify::RuleOutcome::Candidate(c) => Some(c),
                    verify::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::RuleOutcome::None => None,
                }
            }
            ledger::RuleFamily::CutoffJump => {
                let active_level = input.model.levels().get(artifacts.active_slot);
                let offset_f = active_level.map_or(0.0, |l| l.offset as f64);
                let step = if active_level.is_some_and(|l| l.grid.is_some()) {
                    1.0
                } else {
                    1e-4
                };
                let target = input
                    .incumbent
                    .map(|inc| {
                        crate::heur::verify::evaluate_level_objective_exact(
                            input.model,
                            artifacts.active_slot,
                            inc,
                        )
                    })
                    .and_then(|r| crate::heur::verify::rational_to_f64(&r))
                    .map_or(0_i64, |v| {
                        crate::heur::verify::round_f64_in_box(
                            milp_core::domain::Endpoint::Finite(i64::MIN / 4),
                            milp_core::domain::Endpoint::Finite(i64::MAX / 4),
                            (v - offset_f - step).floor(),
                        )
                    });
                match walk_sat::run_walk_sat_in_suite(
                    input.model,
                    Some(st),
                    input.relaxation,
                    &self.lp_policy,
                    walk_sat::WalkSatSuiteOpts {
                        cfg: walk_sat::WalkSatConfig {
                            mode: walk_sat::WalkSatMode::Cutoff {
                                target_objective: target,
                            },
                            ..Default::default()
                        }
                        .with_frame_budget(frame_budget)
                        .with_lp_cost_hint(artifacts.lp_cost_hint_sub_ticks),
                        local_boxes: artifacts.local_boxes,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::RuleOutcome::Candidate(c) => Some(c),
                    verify::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::RuleOutcome::None => None,
                }
            }
            ledger::RuleFamily::FeasibilityPump => {
                match pump::run_feasibility_pump_with_live_lp(
                    input.model,
                    Some(st),
                    pump::PumpRequest {
                        relaxation: input.relaxation,
                        heur_policy: input.policy,
                        lp_policy: &self.lp_policy,
                        warm_basis: artifacts.warm_basis,
                        lowered: artifacts.lowered,
                        cfg: pump::PumpConfig::default()
                            .with_frame_budget(frame_budget)
                            .with_lp_cost_hint(artifacts.lp_cost_hint_sub_ticks),
                    },
                    pump::PumpSuiteOpts {
                        shared_model: artifacts.shared_model,
                        local_boxes: artifacts.local_boxes,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    artifacts.live_lp,
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::RuleOutcome::Candidate(c) => Some(c),
                    verify::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::RuleOutcome::None => None,
                }
            }
            ledger::RuleFamily::Dive(arm) => {
                match dive::run_dive_with_live_lp(
                    input.model,
                    Some(st),
                    dive::DiveRequest {
                        arm,
                        relaxation: input.relaxation,
                        incumbent_f64: inc_f64.as_deref(),
                        heur_policy: input.policy,
                        lp_policy: &self.lp_policy,
                        warm_basis: artifacts.warm_basis,
                        lowered: artifacts.lowered,
                        cfg: dive::DiveConfig::default()
                            .with_frame_budget(frame_budget)
                            .with_lp_cost_hint(artifacts.lp_cost_hint_sub_ticks),
                    },
                    dive::DiveSuiteOpts {
                        shared_model: artifacts.shared_model,
                        hints: dive::DiveHints::new()
                            .with_root_point(artifacts.root_point)
                            .with_pseudocosts(artifacts.pseudocosts),
                        local_boxes: artifacts.local_boxes,
                        defer_completion: artifacts.defer_completion,
                        active_slot: artifacts.active_slot,
                    },
                    artifacts.live_lp,
                    cancel,
                    frame.clock_mut(),
                )? {
                    verify::RuleOutcome::Candidate(c) => Some(c),
                    verify::RuleOutcome::PendingSkeletons(list) => {
                        skeletons = list;
                        None
                    }
                    verify::RuleOutcome::None => None,
                }
            }
            ledger::RuleFamily::Rens => match input.relaxation {
                Some(rel) => neighborhood::run_rens_with_context(
                    input.model,
                    rel,
                    sub_ctx,
                    cancel,
                    frame.clock_mut(),
                )?
                .into_parts(&mut submip_reach),
                None => None,
            },
            ledger::RuleFamily::Rins => match (input.relaxation, input.incumbent) {
                (Some(rel), Some(inc)) => neighborhood::run_rins_with_context(
                    input.model,
                    rel,
                    inc,
                    sub_ctx,
                    cancel,
                    frame.clock_mut(),
                )?
                .into_parts(&mut submip_reach),
                _ => None,
            },
            ledger::RuleFamily::Crossover => {
                match (input.incumbent, pool.diverse_partner(input.model)) {
                    (Some(inc), Some(partner)) => neighborhood::run_crossover_with_context(
                        input.model,
                        inc,
                        partner.candidate.values.as_slice(),
                        sub_ctx,
                        cancel,
                        frame.clock_mut(),
                    )?
                    .into_parts(&mut submip_reach),
                    _ => None,
                }
            }
            ledger::RuleFamily::Dins => match input.relaxation {
                Some(rel) => neighborhood::run_dins_with_context(
                    input.model,
                    rel,
                    pool,
                    sub_ctx,
                    cancel,
                    frame.clock_mut(),
                )?
                .into_parts(&mut submip_reach),
                None => None,
            },
            ledger::RuleFamily::LocalBranching => match input.incumbent {
                Some(inc) => neighborhood::run_local_branching_with_context(
                    input.model,
                    inc,
                    neighborhood::LocalBranchingRadius::PolicyAuto(input.relaxation),
                    sub_ctx,
                    cancel,
                    frame.clock_mut(),
                )?
                .into_parts(&mut submip_reach),
                None => None,
            },
            ledger::RuleFamily::Proximity => match input.incumbent {
                Some(inc) => neighborhood::run_proximity_with_context(
                    input.model,
                    inc,
                    sub_ctx,
                    cancel,
                    frame.clock_mut(),
                )?
                .into_parts(&mut submip_reach),
                None => None,
            },
            ledger::RuleFamily::Polish => {
                let (polish_cand, _) = polish::run_polish_detailed(
                    input.model,
                    polish::PolishRequest {
                        pool,
                        incumbent: input.incumbent,
                        heur_policy: &sub_heur_policy,
                        lp_policy: &self.lp_policy,
                        cfg: polish::PolishConfig {
                            active_slot: artifacts.active_slot,
                            ..polish::PolishConfig::default()
                        },
                    },
                    cancel,
                    frame.clock_mut(),
                )?;
                polish_cand
            }
        };

        let _ = frame.finish();
        let _ = input.metrics;

        let outcome = match cand {
            Some(c) => heur::HeurOutcome::Candidate(c),
            None => heur::HeurOutcome::NoCandidate,
        };
        Ok(AdapterRunResult {
            outcome,
            skeletons,
            lock_fixing_partial,
            submip_reach,
        })
    }

    fn run_with_basis(
        &self,
        st: &structure::Structure,
        pool: &ledger::CandidatePool,
        input: heur::HeurRunInput<'_>,
        artifacts: SharedLpArtifacts<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<heur::HeurOutcome, heur::HeurError> {
        let res = self.run_with_basis_outcome(st, pool, input, artifacts, cancel, clock)?;
        Ok(res.outcome)
    }
}

impl heur::PrimalHeuristic for RuleAdapter {
    fn slot(&self) -> policy::HeuristicSlot {
        self.rule.slot()
    }

    fn source(&self) -> heur::CandidateSource {
        self.rule.source()
    }

    fn run(
        &mut self,
        input: heur::HeurRunInput<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<heur::HeurOutcome, heur::HeurError> {
        let mut frame = clock.push_frame(input.budget.as_cap());
        let st = structure::Structure::extract_from_model(input.model, frame.clock_mut());
        if frame.is_expired() {
            let _ = frame.finish();
            return Ok(heur::HeurOutcome::NoCandidate);
        }
        let pool = ledger::CandidatePool::new(4);
        let outcome = self.run_with_shared(&st, &pool, input, None, frame.clock_mut())?;
        let _ = frame.finish();

        Ok(outcome)
    }
}

/// Request context supplied to [`HeurSuite::run_stage`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct SuiteStageRequest<'a> {
    /// Target execution phase (`PreLp`, `Root`, `Tree`, or `Polish`).
    pub stage: heur::ExecutionStage,
    /// Canonical working kernel model.
    pub model: &'a model::Model,
    /// Optional active LP relaxation iterate.
    pub relaxation: Option<&'a space::Relaxed>,
    /// Pre-extracted structural knowledge graph if already cached at root.
    pub structure: Option<&'a structure::Structure>,
    /// Current optimality gap regime for ROI budgeting.
    pub gap: heur::GapStatus,
    /// Cumulative dual progress state (`Nominal` or `Stagnated`).
    pub dual_stagnated: heur::DualStagnationState,
    /// Explored tree node count (`0` at root or pre-LP).
    pub tree_nodes_explored: u64,
    /// Cumulative node and LP work metrics.
    pub metrics: &'a metrics::Metrics,
    /// Optional deterministic total budget across the portfolio rules in this stage.
    pub stage_budget_sub_ticks: Option<u64>,
    /// Optional cooperative cancellation signal.
    pub cancel: Option<&'a clock::CancelToken>,
    /// Optional explicit rule subset overriding stage portfolio selection.
    pub selected_rules: Option<&'a [ledger::RuleFamily]>,
    /// Active lexicographic objective level slot.
    pub active_slot: usize,
}

impl<'a> SuiteStageRequest<'a> {
    /// Overrides the stage heuristic portfolio with an explicit rule slice.
    #[must_use]
    pub const fn with_rules(mut self, rules: &'a [ledger::RuleFamily]) -> Self {
        self.selected_rules = Some(rules);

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
}

/// Sub-tick work attribution summary captured by the most recent [`HeurSuite::run_stage`] call.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageWorkSummary {
    /// Total sub-ticks spent across all rules in the stage.
    pub total_sub_ticks: u64,
    /// Sub-ticks spent in LNS / polishing sub-MIP rules.
    pub sub_mip_sub_ticks: u64,
    /// Sub-ticks spent in LP-backed heuristic rules (pump, diving, LNS sub-MIPs).
    pub heur_lp_sub_ticks: u64,
}

/// Stateful heuristic portfolio orchestrator combining the 49-slot ROI ledger,
/// sliding-window [`ledger::DiveBandit`], and ranked [`ledger::CandidatePool`].
#[derive(Clone, Debug)]
pub struct HeurSuite {
    /// 49-slot ROI ledger recording calls, hits, misses, and deterministic work.
    pub ledger: heur::HeuristicLedger,
    /// Legacy bandit field retained for API compatibility; selection routes through `ledger`.
    #[deprecated(note = "unified via HeuristicLedger and DiveBandit::select_arm_from_ledger")]
    pub bandit: ledger::DiveBandit,
    /// Deterministic ranked incumbent pool feeding LNS and polish heuristics.
    pub pool: ledger::CandidatePool,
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
    lns_cursor: usize,
    last_stage_work: StageWorkSummary,
    dual_bound: Option<f64>,
    completion: ledger::CompletionAccount,
}

impl HeurSuite {
    /// Constructs a heuristic portfolio suite backed by `heur_policy` and `lp_policy`.
    #[must_use]
    #[allow(deprecated)]
    pub fn new(heur_policy: policy::HeurPolicy, lp_policy: policy::LpBridgePolicy) -> Self {
        Self {
            ledger: heur::HeuristicLedger::new(),
            bandit: ledger::DiveBandit::from_policy(&heur_policy.dive_and_pump),
            pool: ledger::CandidatePool::new(8),
            heur_policy,
            lp_policy,
            warm_basis: None,
            lowered: None,
            shared_model: None,
            root_point: None,
            pre_lp_seed: None,
            root_row_duals: None,
            lp_cost_hint_sub_ticks: None,
            lns_cursor: 0,
            last_stage_work: StageWorkSummary::default(),
            dual_bound: None,
            completion: ledger::CompletionAccount::default(),
        }
    }

    /// Constructs a heap-boxed heuristic portfolio suite to keep large search frames small.
    #[must_use]
    pub(crate) fn new_boxed(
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

    /// Attaches an optional finite dual objective bound used for relative gap checks.
    pub(crate) fn set_dual_bound(&mut self, dual_bound: Option<f64>) {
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

    pub(crate) fn set_pre_lp_seed(&mut self, seed: Option<Vec<i64>>) {
        self.pre_lp_seed = seed;
    }

    pub(crate) fn take_pre_lp_seed(&mut self) -> Option<Vec<i64>> {
        self.pre_lp_seed.take()
    }

    /// Attaches an optional root LP primal vector used to orient `DiveArm::Linesearch`.
    pub fn set_root_point(&mut self, root_point: Option<Vec<f64>>) {
        self.root_point = root_point;
    }

    /// Attaches optional root LP linear-row dual multipliers used to guide `SetCover`.
    pub(crate) fn set_root_row_duals(&mut self, duals: Option<Vec<f64>>) {
        self.root_row_duals = duals;
    }

    /// Attaches an optional reference LP solve cost in sub-ticks for scaling heuristic LP caps.
    pub(crate) fn set_lp_cost_hint_sub_ticks(&mut self, lp_cost_sub_ticks: u64) {
        self.lp_cost_hint_sub_ticks = (lp_cost_sub_ticks > 0).then_some(lp_cost_sub_ticks);
    }

    /// Work for the next fresh completion attempt.
    pub(crate) fn completion_attempt_cap_sub(
        &self,
        km: &model::Model,
        metrics: &metrics::Metrics,
    ) -> u64 {
        let seed = sibling_completion_cap_for_policy(
            km,
            metrics,
            &self.lp_policy,
            self.lp_cost_hint_sub_ticks,
        );

        self.completion.grant_sub_ticks(seed, 0)
    }

    /// Hands out the completion account (its measured cost and parked attempt).
    pub(crate) fn take_completion_account(&mut self) -> ledger::CompletionAccount {
        std::mem::take(&mut self.completion)
    }

    /// Adopts a completion account handed out by another suite of the same model.
    pub(crate) fn adopt_completion_account(&mut self, account: ledger::CompletionAccount) {
        self.completion.adopt(account);
    }

    /// Minimum useful budget for a pre-LP partial-fixing sub-MIP on `km` (scaled from setup cost).
    fn lock_fixing_submip_min_sub(km: &model::Model) -> u64 {
        ledger::LnsCostPrior::for_model(&clock::FamilyWeights::default(), km, 0)
            .setup_sub_ticks
            .saturating_mul(2)
            .max(clock::DetClock::work_units_to_sub_ticks(4_096))
    }

    /// Budget of the pre-LP partial-fixing sub-MIP that follows a lock-fixing rule fixing at
    /// least half of its free integers, or `None` when that sub-MIP does not run.
    fn lock_fixing_submip_budget(
        &self,
        req: &SuiteStageRequest<'_>,
        rule: ledger::RuleFamily,
        partial: Option<&LockFixingPartialFixing>,
        search_spent: u64,
    ) -> Option<u64> {
        let pf = partial?;
        if req.stage != heur::ExecutionStage::PreLp
            || rule != ledger::RuleFamily::LockFixing
            || pf.free_integers == 0
            || pf.fixed.is_empty()
            || pf.fixed.len().saturating_mul(2) < pf.free_integers
            || self.heur_policy.submip.enabled != policy::Switch::On
        {
            return None;
        }
        let raw = pre_lp_fixing_submip_cap_sub(req.model, &self.heur_policy.submip);
        let avail = req
            .stage_budget_sub_ticks
            .map_or(raw, |cap| raw.min(cap.saturating_sub(search_spent)));
        let gate = Self::lock_fixing_submip_min_sub(req.model);

        (avail >= gate).then_some(avail)
    }

    /// Notifies the 49-slot ledger of a global dual-bound improvement, halving
    /// standard miss backoff while uniformly skipping all LNS slots when configured.
    pub fn notify_dual_bound_improved(&mut self) {
        self.ledger
            .record_dual_bound_improved(&self.heur_policy.submip);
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
    /// (`root_point` and [`branch::PseudocostTable`]) to LP diving rules.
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
    fn rank_root_lns_rules(&self, rules: &mut [ledger::RuleFamily], prior: ledger::LnsCostPrior) {
        let is_lns = |r: &ledger::RuleFamily| r.lns_class() == heur::LnsClass::Lns;
        let mut lns: Vec<ledger::RuleFamily> = rules.iter().copied().filter(is_lns).collect();
        if lns.len() < 2 {
            return;
        }
        self.ledger.rank_lns_rules(&mut lns, prior);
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

    pub(crate) fn run_rules_with_live_lp(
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
        if self.heur_policy.enabled == policy::Switch::Off
            || clock.is_frame_expired()
            || clock::CancelToken::any_cancelled(req.cancel)
        {
            return Ok(Vec::new());
        }

        let has_local_inc = self.pool.best().is_some();
        let has_incumbent = has_local_inc
            || (req.stage == heur::ExecutionStage::Tree && req.gap != heur::GapStatus::NoIncumbent);
        if req.stage == heur::ExecutionStage::PreLp
            && (self.heur_policy.pre_lp_enabled == policy::Switch::Off
                || (has_incumbent
                    && self.heur_policy.pre_lp_skip_when_incumbent_present == policy::Switch::On))
        {
            return Ok(Vec::new());
        }

        let tree_lp_sub = req
            .metrics
            .phase_sub_ticks(metrics::Phase::NodeLp)
            .saturating_add(req.metrics.phase_sub_ticks(metrics::Phase::RootLp));
        let mut rules = match req.selected_rules {
            Some(explicit) => explicit.to_vec(),
            None => self.select_rules_for_stage(
                req.stage,
                has_incumbent,
                has_local_inc,
                req.gap,
                req.relaxation.is_some(),
                tree_lp_sub,
            ),
        };
        rules.retain(|&rule| self.rule_inputs_ready(rule, req.relaxation));
        let root_lp_sub = req.metrics.phase_sub_ticks(metrics::Phase::RootLp);
        let eff_root_lp_sub = self
            .lp_cost_hint_sub_ticks
            .map_or(root_lp_sub, |h| root_lp_sub.max(h));
        let lns_prior =
            ledger::LnsCostPrior::for_model(&clock.weights(), req.model, eff_root_lp_sub);
        let lns_prior = if req.stage == heur::ExecutionStage::Tree {
            ledger::LnsCostPrior::for_tree(
                lns_prior.setup_sub_ticks,
                req.model.total_nnz(),
                req.metrics,
            )
        } else {
            lns_prior
        };
        let node_lp_sub = req.metrics.phase_sub_ticks(metrics::Phase::NodeLp);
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

        let int_density = req.model.integer_density_per_mille();
        let mut discovered = Vec::new();
        let total_rules = rules.len();
        let mut search_spent: u64 = 0;
        let mut comp_spent_total: u64 = 0;
        let mut ran_post_inc_cutoff = false;
        let model_has_cont = req.model.has_continuous_columns();
        // Every rule of the stage earns one completion attempt; unused attempts flow forward.
        let comp_seed = if model_has_cont {
            sibling_completion_cap_for_policy(
                req.model,
                req.metrics,
                &self.lp_policy,
                self.lp_cost_hint_sub_ticks,
            )
        } else {
            0
        };
        // An attempt is granted its share of the completion plus its own priced overhead.
        let attempt_cap = |completion: &ledger::CompletionAccount,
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

        for (idx, rule) in rules.into_iter().enumerate() {
            if clock.is_frame_expired() || clock::CancelToken::any_cancelled(req.cancel) {
                break;
            }
            let has_local_inc = self.pool.best().is_some();
            let has_incumbent = has_local_inc
                || (req.stage == heur::ExecutionStage::Tree
                    && req.gap != heur::GapStatus::NoIncumbent);
            let is_lns_rule = rule.lns_class() == heur::LnsClass::Lns;
            let lns_useful = if is_lns_rule {
                self.ledger.lns_useful_cost_sub_ticks(rule, lns_prior)
            } else {
                0
            };
            let rem_stage_budget = req
                .stage_budget_sub_ticks
                .map(|cap| cap.saturating_sub(search_spent));
            let need_legacy_allowance = rem_stage_budget.is_none()
                || (req.stage != heur::ExecutionStage::Tree
                    && !(req.stage == heur::ExecutionStage::Root
                        && req.gap != heur::GapStatus::Nominal)
                    && !(req.stage == heur::ExecutionStage::PreLp && !has_incumbent));
            let raw_allowance = if need_legacy_allowance {
                Some(self.ledger.stage_allowance(
                    heur::AllowanceRequest {
                        slot: rule.slot(),
                        stage: req.stage,
                        gap: req.gap,
                        total_node_work_sub_ticks: req.metrics.search_phase_sub_ticks(),
                        cumulative_lp_work_sub_ticks: root_lp_sub.saturating_add(node_lp_sub),
                        tree_nodes_explored: req.tree_nodes_explored,
                        integer_density_per_mille: int_density,
                        dual_stagnated: req.dual_stagnated,
                        lns_class: rule.lns_class(),
                        lns_useful_sub_ticks: lns_useful,
                        tree_lp_axis_sub_ticks: ledger::tree_lp_axis_sub_ticks(
                            is_lns_rule,
                            node_lp_sub,
                            root_lp_sub,
                        ),
                    },
                    &self.heur_policy,
                ))
            } else {
                None
            };
            let nnz = req.model.total_nnz().max(1);
            let nnz_u64 = u64::try_from(nnz).unwrap_or(u64::MAX);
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
            // Scale root LNS sub-MIP calls continuously from RootLp and one useful call.
            let root_lns_cap = if req.stage == heur::ExecutionStage::Root && is_lns_rule {
                root_lns_cap_sub_ticks(eff_root_lp_sub, lns_useful)
            } else {
                None
            };
            // One useful call within the per-call cap; the tree scheduler admitted it on this.
            let tree_lns_need = ledger::capped_lns_useful(lns_useful, &self.heur_policy.submip);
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
                let effective = if (req.stage == heur::ExecutionStage::Root
                    && req.gap != heur::GapStatus::Nominal)
                    || (req.stage == heur::ExecutionStage::PreLp && !has_incumbent)
                {
                    bounded_elastic
                } else if req.stage == heur::ExecutionStage::Tree
                    && rule.lns_class() == heur::LnsClass::Lns
                {
                    // The tree scheduler and compute_tree_heur_budget already applied pool credit,
                    // useful floor, and submip_work_cap; honor rem_stage without legacy re-clamping.
                    bounded_elastic.max(tree_lns_need).min(rem_stage)
                } else if req.stage == heur::ExecutionStage::Tree
                    && rule.lns_class() == heur::LnsClass::Standard
                {
                    // The tree scheduler already applied the slot allowance and useful floor.
                    bounded_elastic
                } else {
                    raw_allowance
                        .map_or(0, |a| a.sub_ticks())
                        .min(bounded_elastic)
                };
                // A root sub-MIP gets at least one useful call or passes its share on.
                let effective = if req.stage == heur::ExecutionStage::Root && is_lns_rule {
                    if lns_useful > rem_stage {
                        continue;
                    }
                    effective.max(lns_useful)
                } else {
                    effective
                };
                policy::DetBudget::from_sub_ticks(effective)
            } else {
                let fallback_allowance =
                    raw_allowance.unwrap_or_else(|| policy::DetBudget::from_sub_ticks(0));
                if let Some(sc) = root_lns_cap.or(root_size_cap) {
                    policy::DetBudget::from_sub_ticks(fallback_allowance.sub_ticks().min(sc))
                } else if req.stage == heur::ExecutionStage::Tree
                    && rule.lns_class() == heur::LnsClass::Lns
                    && fallback_allowance.sub_ticks() > 0
                {
                    policy::DetBudget::from_sub_ticks(
                        fallback_allowance.sub_ticks().max(tree_lns_need),
                    )
                } else {
                    fallback_allowance
                }
            };
            if allowance.sub_ticks() == 0 {
                continue;
            }

            let rule_mark = HeurClockMark::start(clock);
            let mut frame = clock.push_frame(allowance.as_cap());
            let adapter = RuleAdapter::new(rule, self.lp_policy);
            let inc_slice = self.pool.best().map(|b| b.candidate.values.as_slice());
            let rule_heur_policy = if rule.lns_class() == heur::LnsClass::Lns {
                cap_submip_policy(self.heur_policy, allowance.sub_ticks())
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
                metrics: req.metrics,
            };

            let rule_defer_completion = model_has_cont
                && !matches!(
                    rule,
                    ledger::RuleFamily::FeasibilityPump | ledger::RuleFamily::FeasibilityJump
                );
            let run_res = run_with_shared_structures(
                &adapter,
                &self.pool,
                st,
                run_input,
                SharedLpArtifacts {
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
                },
                req.cancel,
                frame.clock_mut(),
            )?;
            let _ = frame.finish();
            let (spent, rule_lp_sub) = rule_mark.finish(clock);
            self.ledger
                .record_submip_reach(rule.slot(), spent, run_res.submip_reach);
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
                    let comp_mark = HeurClockMark::start(clock);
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
                                self.completion.park(ledger::PendingCompletion {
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
                            self.completion.park(ledger::PendingCompletion {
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
                    self.completion.park(ledger::PendingCompletion {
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
                    let (sub_out, fix_spent, fix_lp_sub) = self.run_pre_lp_fixing_submip(
                        req.model,
                        prefix,
                        req.active_slot,
                        avail_fix_budget,
                        req.cancel,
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
                            let (retry_out, retry_spent, retry_lp_sub) = self
                                .run_pre_lp_fixing_submip(
                                    req.model,
                                    half_prefix,
                                    req.active_slot,
                                    retry_cap,
                                    req.cancel,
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
            let mut improvement_ppm = 0_u64;
            let outcome = if let Some(c) = cand {
                let inserted = self.pool.insert(req.model, c.clone());
                if inserted {
                    improved_best = prev_best_obj
                        .as_ref()
                        .is_none_or(|prev| c.objective < *prev);
                    discovered.push(c.clone());
                    if improved_best {
                        improvement_ppm = ledger::compute_improvement_ppm(
                            prev_best_obj.as_ref(),
                            &c.objective,
                            self.dual_bound,
                        );
                        heur::SlotOutcome::FoundSolution
                    } else {
                        heur::SlotOutcome::NoSolution
                    }
                } else {
                    heur::SlotOutcome::NoSolution
                }
            } else {
                heur::SlotOutcome::NoSolution
            };

            let delta = heur::LedgerDelta {
                slot: rule.slot(),
                work_spent_sub_ticks: rule_spent_total,
                outcome,
                improvement_ppm,
            };
            self.ledger.record(delta);
            if req.stage == heur::ExecutionStage::Tree {
                self.ledger.record_tree_dive_family(delta);
                self.ledger.record_tree_work(rule_spent_total);
                self.ledger.record_tree_call(rule.slot(), rule_spent_total);
                self.ledger
                    .record_tree_lp_checkpoint(rule.slot(), tree_lp_sub);
            }

            if req.stage == heur::ExecutionStage::PreLp && !discovered.is_empty() {
                break;
            }

            // Short post-incumbent CutoffJump polish in Root/Tree when rel_gap > 5% (or no bound).
            if improved_best
                && !ran_post_inc_cutoff
                && rule.lns_class() == heur::LnsClass::Standard
                && rule != ledger::RuleFamily::CutoffJump
                && matches!(
                    req.stage,
                    heur::ExecutionStage::Root | heur::ExecutionStage::Tree
                )
                && !clock.is_frame_expired()
                && !clock::CancelToken::any_cancelled(req.cancel)
            {
                let lb_f64 = self.dual_bound.or_else(|| {
                    let rel = req.relaxation?;
                    let active_level = req.model.levels().get(req.active_slot)?;
                    let mut acc = active_level.offset as f64;
                    let mut scan_ops = 0_u64;
                    for term in req.model.level_terms(req.active_slot) {
                        scan_ops = scan_ops.saturating_add(1);
                        if scan_ops >= 64 {
                            clock.record(clock::CounterFamily::Scan, scan_ops);
                            scan_ops = 0;
                            if clock.is_frame_expired() {
                                return None;
                            }
                        }
                        if let Some(x) = rel.value(term.column)
                            && x.is_finite()
                        {
                            acc += (term.coeff as f64) * x;
                        }
                    }
                    if scan_ops > 0 {
                        clock.record(clock::CounterFamily::Scan, scan_ops);
                    }
                    (!clock.is_frame_expired() && acc.is_finite()).then_some(acc)
                });
                let ub_f64 = self
                    .pool
                    .best()
                    .map(|b| b.candidate.objective.to_f64_lossy())
                    .filter(|v| v.is_finite());
                let cutoff_jump_gap_ok = match (lb_f64, ub_f64) {
                    (Some(lb), Some(ub)) => {
                        let scale = ub.abs().max(lb.abs()).max(1.0);
                        ((ub - lb) / scale) > 0.05
                    }
                    _ => true,
                };
                if cutoff_jump_gap_ok && !clock.is_frame_expired() {
                    let rem_for_jump = req
                        .stage_budget_sub_ticks
                        .map(|cap| cap.saturating_sub(search_spent));
                    if rem_for_jump != Some(0) {
                        ran_post_inc_cutoff = true;
                        let nnz_u64 = u64::try_from(nnz).unwrap_or(1);
                        let short_raw =
                            clock::DetClock::work_units_to_sub_ticks(nnz_u64.saturating_mul(4))
                                .max(clock::DetClock::work_units_to_sub_ticks(512));
                        let jump_cap = rem_for_jump
                            .map_or(short_raw, |rem| short_raw.min(rem))
                            .max(1);
                        let jump_budget = policy::DetBudget::from_sub_ticks(jump_cap);
                        let jump_mark = HeurClockMark::start(clock);
                        let mut jump_frame = clock.push_frame(jump_budget.as_cap());
                        let jump_adapter =
                            RuleAdapter::new(ledger::RuleFamily::CutoffJump, self.lp_policy);
                        let jump_inc = self.pool.best().map(|b| b.candidate.values.as_slice());
                        let jump_input = heur::HeurRunInput {
                            stage: req.stage,
                            model: req.model,
                            relaxation: req.relaxation,
                            incumbent: jump_inc,
                            policy: &self.heur_policy,
                            budget: jump_budget,
                            metrics: req.metrics,
                        };
                        let jump_res = run_with_shared_structures(
                            &jump_adapter,
                            &self.pool,
                            st,
                            jump_input,
                            SharedLpArtifacts {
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
                            },
                            req.cancel,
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
                        let jump_prev_best =
                            self.pool.best().map(|e| e.candidate.objective.clone());
                        let (jump_outcome, jump_imp_ppm) = if let Some(jc) = jump_cand {
                            let jump_improved = jump_prev_best
                                .as_ref()
                                .is_none_or(|prev| jc.objective < *prev);
                            if self.pool.insert(req.model, jc.clone()) && jump_improved {
                                let ppm = ledger::compute_improvement_ppm(
                                    jump_prev_best.as_ref(),
                                    &jc.objective,
                                    self.dual_bound,
                                );
                                discovered.push(jc);
                                (heur::SlotOutcome::FoundSolution, ppm)
                            } else {
                                (heur::SlotOutcome::NoSolution, 0)
                            }
                        } else {
                            (heur::SlotOutcome::NoSolution, 0)
                        };
                        let jump_slot = ledger::RuleFamily::CutoffJump.slot();
                        self.ledger.record(heur::LedgerDelta {
                            slot: jump_slot,
                            work_spent_sub_ticks: jump_spent,
                            outcome: jump_outcome,
                            improvement_ppm: jump_imp_ppm,
                        });
                        if req.stage == heur::ExecutionStage::Tree {
                            let jump_lp_axis =
                                ledger::tree_lp_axis_sub_ticks(false, node_lp_sub, root_lp_sub);
                            self.ledger.record_tree_work(jump_spent);
                            self.ledger.record_tree_call(jump_slot, jump_spent);
                            self.ledger
                                .record_tree_lp_checkpoint(jump_slot, jump_lp_axis);
                        }
                    }
                }
            }
        }

        Ok(discovered)
    }

    fn select_rules_for_stage(
        &mut self,
        stage: heur::ExecutionStage,
        has_incumbent: bool,
        has_local_inc: bool,
        gap: heur::GapStatus,
        has_lp: bool,
        tree_lp_sub: u64,
    ) -> Vec<ledger::RuleFamily> {
        let mut out = Vec::new();
        match stage {
            heur::ExecutionStage::PreLp => {
                out.extend_from_slice(&[
                    ledger::RuleFamily::Rounding,
                    ledger::RuleFamily::LockFixing,
                    ledger::RuleFamily::DepGraph,
                    ledger::RuleFamily::RapidClique,
                    ledger::RuleFamily::Shift,
                    ledger::RuleFamily::IntervalSweep,
                    ledger::RuleFamily::SetCover,
                    ledger::RuleFamily::FeasibilityJump,
                ]);
            }
            heur::ExecutionStage::Root => {
                if has_lp {
                    out.push(ledger::RuleFamily::Rounding);
                }
                if has_incumbent {
                    out.extend_from_slice(&[
                        ledger::RuleFamily::LockFixing,
                        ledger::RuleFamily::Shift,
                        ledger::RuleFamily::DepGraph,
                        ledger::RuleFamily::RapidClique,
                        ledger::RuleFamily::SetCover,
                        ledger::RuleFamily::FeasibilityPump,
                    ]);
                    if let Some(arm) = ledger::DiveBandit::select_arm_from_ledger(
                        &self.ledger,
                        false,
                        &self.heur_policy.dive_and_pump,
                        u8::MAX,
                    ) {
                        out.push(ledger::RuleFamily::Dive(arm));
                    }
                    out.extend_from_slice(&[
                        ledger::RuleFamily::CutoffJump,
                        ledger::RuleFamily::Rins,
                    ]);
                    if self.pool.entries().len() >= 2 {
                        out.push(ledger::RuleFamily::Crossover);
                    }
                    out.extend_from_slice(&[
                        ledger::RuleFamily::Dins,
                        ledger::RuleFamily::LocalBranching,
                    ]);
                } else {
                    out.extend_from_slice(&[
                        ledger::RuleFamily::LockFixing,
                        ledger::RuleFamily::FeasibilityJump,
                        ledger::RuleFamily::FeasibilityPump,
                    ]);
                    if let Some(arm) = ledger::DiveBandit::select_arm_from_ledger(
                        &self.ledger,
                        false,
                        &self.heur_policy.dive_and_pump,
                        u8::MAX,
                    ) {
                        out.push(ledger::RuleFamily::Dive(arm));
                    }
                    if has_lp {
                        out.push(ledger::RuleFamily::Rens);
                    }
                    out.extend_from_slice(&[
                        ledger::RuleFamily::Shift,
                        ledger::RuleFamily::DepGraph,
                        ledger::RuleFamily::RapidClique,
                        ledger::RuleFamily::SetCover,
                    ]);
                }
            }
            heur::ExecutionStage::Tree => {
                let rounding_rule = ledger::RuleFamily::Rounding;
                if has_lp
                    && self.ledger.is_tree_slot_due(
                        rounding_rule.slot(),
                        tree_lp_sub,
                        has_incumbent,
                        &self.heur_policy.ledger,
                    )
                {
                    out.push(rounding_rule);
                }
                let jump_rule = if has_incumbent {
                    ledger::RuleFamily::CutoffJump
                } else {
                    ledger::RuleFamily::FeasibilityJump
                };
                if (!has_incumbent || gap == heur::GapStatus::Wide)
                    && self.ledger.is_tree_slot_due(
                        jump_rule.slot(),
                        tree_lp_sub,
                        has_incumbent,
                        &self.heur_policy.ledger,
                    )
                {
                    out.push(jump_rule);
                }
                if (!has_incumbent || gap == heur::GapStatus::Wide)
                    && let Some(arm) = ledger::DiveBandit::select_arm_from_ledger(
                        &self.ledger,
                        false,
                        &self.heur_policy.dive_and_pump,
                        u8::MAX,
                    )
                {
                    let dive_rule = ledger::RuleFamily::Dive(arm);
                    let fam_stat = self.ledger.slot(ledger::DIVE_FAMILY_SLOT);
                    let due_slot = if fam_stat.tree_calls > 0 {
                        ledger::DIVE_FAMILY_SLOT
                    } else {
                        dive_rule.slot()
                    };
                    if self.ledger.is_tree_slot_due(
                        due_slot,
                        tree_lp_sub,
                        has_incumbent,
                        &self.heur_policy.ledger,
                    ) {
                        out.push(dive_rule);
                    }
                }
                let lns_ring: &[ledger::RuleFamily] = if has_incumbent {
                    if has_local_inc {
                        if self.pool.entries().len() >= 2 {
                            &[
                                ledger::RuleFamily::Rins,
                                ledger::RuleFamily::Crossover,
                                ledger::RuleFamily::Dins,
                                ledger::RuleFamily::LocalBranching,
                                ledger::RuleFamily::Proximity,
                            ]
                        } else {
                            &[
                                ledger::RuleFamily::Rins,
                                ledger::RuleFamily::Dins,
                                ledger::RuleFamily::LocalBranching,
                                ledger::RuleFamily::Proximity,
                            ]
                        }
                    } else {
                        &[]
                    }
                } else if has_lp {
                    &[ledger::RuleFamily::Rens]
                } else {
                    &[]
                };
                if !lns_ring.is_empty() {
                    let start = self.lns_cursor % lns_ring.len();
                    for offset in 0..lns_ring.len() {
                        let idx = (start + offset) % lns_ring.len();
                        if let Some(&lns_rule) = lns_ring.get(idx)
                            && self.ledger.is_tree_slot_due(
                                lns_rule.slot(),
                                tree_lp_sub,
                                has_incumbent,
                                &self.heur_policy.ledger,
                            )
                        {
                            self.lns_cursor = (idx + 1) % lns_ring.len();
                            out.push(lns_rule);
                            break;
                        }
                    }
                }
            }
            heur::ExecutionStage::Polish => {
                if has_incumbent {
                    out.push(ledger::RuleFamily::Polish);
                }
            }
        }

        out
    }

    fn rule_inputs_ready(
        &self,
        rule: ledger::RuleFamily,
        relaxation: Option<&space::Relaxed>,
    ) -> bool {
        let sub = &self.heur_policy.submip;
        match rule {
            ledger::RuleFamily::Rens => {
                sub.enabled.is_on() && sub.rens_enabled.is_on() && relaxation.is_some()
            }
            ledger::RuleFamily::Rins => {
                sub.enabled.is_on()
                    && sub.rins_enabled.is_on()
                    && relaxation.is_some()
                    && self.pool.best().is_some()
            }
            ledger::RuleFamily::Crossover => {
                sub.enabled.is_on()
                    && sub.crossover_enabled.is_on()
                    && self.pool.entries().len() >= 2
            }
            ledger::RuleFamily::Dins => {
                sub.enabled.is_on()
                    && sub.dins_enabled.is_on()
                    && relaxation.is_some()
                    && self.pool.best().is_some()
            }
            ledger::RuleFamily::LocalBranching | ledger::RuleFamily::Proximity => {
                sub.enabled.is_on()
                    && sub.local_branching_enabled.is_on()
                    && self.pool.best().is_some()
            }
            ledger::RuleFamily::Polish => {
                self.heur_policy.polish_submip_enabled.is_on() && self.pool.best().is_some()
            }
            _ => true,
        }
    }

    #[inline(never)]
    fn run_pre_lp_fixing_submip(
        &self,
        model: &model::Model,
        fixed: &[(problem::column::Id, i64)],
        active_slot: usize,
        cap_sub_ticks: u64,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<(submip::SubMipOutcome, u64, u64), heur::HeurError> {
        let fix_mark = HeurClockMark::start(clock);
        let mut fix_frame = clock.push_frame_sub_ticks(cap_sub_ticks);
        let fix_heur_policy = cap_submip_policy(self.heur_policy, cap_sub_ticks);
        let fspec = submip::SubMipSpec {
            fixed_integers: fixed.to_vec(),
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: None,
            source: heur::CandidateSource::Rens,
            slot: ledger::RuleFamily::LockFixing.slot(),
            active_slot,
            stop_mode: neighborhood::SubMipStopMode::StopOnFirst,
        };
        let sub_out = submip::run_submip_detailed(
            model,
            &fspec,
            None,
            &fix_heur_policy,
            &self.lp_policy,
            cancel,
            fix_frame.clock_mut(),
        )?;
        let _ = fix_frame.finish();
        let (spent, lp_sub) = fix_mark.finish(clock);

        Ok((sub_out, spent, lp_sub))
    }
}

fn run_with_shared_structures(
    adapter: &RuleAdapter,
    pool: &ledger::CandidatePool,
    st: &structure::Structure,
    input: heur::HeurRunInput<'_>,
    artifacts: SharedLpArtifacts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<AdapterRunResult, heur::HeurError> {
    if adapter.rule == ledger::RuleFamily::Polish {
        let (cand, _) = polish::run_polish_detailed(
            input.model,
            polish::PolishRequest {
                pool,
                incumbent: input.incumbent,
                heur_policy: input.policy,
                lp_policy: &adapter.lp_policy,
                cfg: polish::PolishConfig {
                    mode: policy::PolishMode::Auto,
                    ..Default::default()
                },
            },
            cancel,
            clock,
        )?;
        let outcome = match cand {
            Some(c) => heur::HeurOutcome::Candidate(c),
            None => heur::HeurOutcome::NoCandidate,
        };
        return Ok(AdapterRunResult {
            outcome,
            skeletons: Vec::new(),
            lock_fixing_partial: None,
            submip_reach: submip::SubMipReach::NotRun,
        });
    }

    adapter.run_with_basis_outcome(st, pool, input, artifacts, cancel, clock)
}

/// Splits a local rule frame budget into `(search_cap_sub_ticks, completion_reserve_sub_ticks)`
/// when `km` contains continuous columns requiring metered exact LP completion.
///
/// Relies strictly on the local rule frame budget and model/policy constants (never global remaining
/// work) so iterative search stops with at least `max(25% of frame, min(50% of frame,
/// completion_min))` remaining for `complete_and_verify_i64`.
pub(crate) fn split_mixed_integer_frame_budget(
    km: &model::Model,
    lp_policy: &policy::LpBridgePolicy,
    frame_budget_sub_ticks: Option<u64>,
) -> Option<(u64, u64)> {
    split_mixed_integer_frame_budget_with_hint(km, lp_policy, frame_budget_sub_ticks, None)
}

/// Splits a local rule frame budget using an optional measured `lp_cost_hint_sub_ticks`.
pub(crate) fn split_mixed_integer_frame_budget_with_hint(
    km: &model::Model,
    lp_policy: &policy::LpBridgePolicy,
    frame_budget_sub_ticks: Option<u64>,
    lp_cost_hint_sub_ticks: Option<u64>,
) -> Option<(u64, u64)> {
    let total = frame_budget_sub_ticks?;
    if !crate::heur::verify::has_continuous_columns(km) || total == 0 {
        return None;
    }
    let completion_min = inline_completion_cap_sub(
        km.total_nnz(),
        km.num_cols(),
        lp_policy.node_work_cap.sub_ticks(),
        lp_cost_hint_sub_ticks,
    );
    let reserve = (total / 4).max(completion_min.min(total / 2));
    let search_cap = total.saturating_sub(reserve).max(1);

    Some((search_cap, reserve))
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, space};

    use crate::heur::{ledger, verify};
    use crate::kernel::{lp_cost, metrics, model};
    use crate::{heur, policy};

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
                    gap: heur::GapStatus::NoIncumbent,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 0,
                    metrics: &m,
                    stage_budget_sub_ticks: None,
                    cancel: None,
                    selected_rules: None,
                    active_slot: 0,
                },
                &mut clk,
            )
            .expect("pre_lp ok");
        assert!(!pre.is_empty());

        let rel = space::Relaxed::new(vec![1.0, 1.0, 0.0, 0.0, 0.0]);
        let _root = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    gap: heur::GapStatus::Wide,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 0,
                    metrics: &m,
                    stage_budget_sub_ticks: None,
                    cancel: None,
                    selected_rules: None,
                    active_slot: 0,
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
                    gap: heur::GapStatus::Nominal,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 10,
                    metrics: &m,
                    stage_budget_sub_ticks: None,
                    cancel: None,
                    selected_rules: None,
                    active_slot: 0,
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
        let mut suite = super::HeurSuite::new(
            policy::HeurPolicy::default(),
            policy::LpBridgePolicy::default(),
        );
        let rel = space::Relaxed::new(vec![0.4, 0.4, 0.4, 0.4, 0.4]);

        // PreLp carries GapStatus::Wide from callers when checking incumbents, yet must run when
        // the suite has no local incumbent.
        let m = metrics::Metrics::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let pre = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::PreLp,
                    model: &km,
                    relaxation: None,
                    structure: None,
                    gap: heur::GapStatus::Wide,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 0,
                    metrics: &m,
                    stage_budget_sub_ticks: None,
                    cancel: None,
                    selected_rules: None,
                    active_slot: 0,
                },
                &mut clk,
            )
            .expect("pre_lp wide gap ok");
        assert!(!pre.is_empty());

        // Tree with GapStatus::Wide and empty local pool treats incumbent as present globally and
        // avoids launching Rens LNS sub-MIPs on an unseeded worker pool.
        let tree_with_gap = suite.select_rules_for_stage(
            heur::ExecutionStage::Tree,
            true,
            false,
            heur::GapStatus::Wide,
            true,
            clock::DetClock::work_units_to_sub_ticks(65_536),
        );
        assert!(!tree_with_gap.contains(&heur::ledger::RuleFamily::Rens));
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
                    gap: heur::GapStatus::NoIncumbent,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 0,
                    metrics: &m,
                    stage_budget_sub_ticks: Some(clock::DetClock::work_units_to_sub_ticks(65_536)),
                    cancel: None,
                    selected_rules: Some(&[heur::ledger::RuleFamily::FeasibilityJump]),
                    active_slot: 0,
                },
                &mut clk,
            )
            .expect("jump ok");
        assert!(!found.is_empty());

        // Single-entry pool Crossover must not increment Crossover misses or run zero-LP build work.
        let cross_slot = heur::ledger::RuleFamily::Crossover.slot();
        let mut single_suite = super::HeurSuite::new(
            policy::HeurPolicy::default(),
            policy::LpBridgePolicy::default(),
        );
        if let Some(first_cand) = found.first() {
            assert!(single_suite.pool.insert(&km, first_cand.clone()));
        }
        assert_eq!(single_suite.pool.entries().len(), 1);
        let _ = single_suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Tree,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    gap: heur::GapStatus::Wide,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 32,
                    metrics: &m,
                    stage_budget_sub_ticks: Some(clock::DetClock::work_units_to_sub_ticks(32_768)),
                    cancel: None,
                    selected_rules: Some(&[heur::ledger::RuleFamily::Crossover]),
                    active_slot: 0,
                },
                &mut clk,
            )
            .expect("cross ok");
        assert_eq!(single_suite.ledger.slot(cross_slot).calls, 0);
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
                    gap: heur::GapStatus::Wide,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 0,
                    metrics: &m,
                    stage_budget_sub_ticks: Some(clock::DetClock::work_units_to_sub_ticks(8_192)),
                    cancel: None,
                    selected_rules: Some(&[
                        heur::ledger::RuleFamily::SetCover,
                        heur::ledger::RuleFamily::RapidClique,
                        heur::ledger::RuleFamily::FeasibilityJump,
                    ]),
                    active_slot: 0,
                },
                &mut clk,
            )
            .expect("pre_lp ok");
        assert!(!found.is_empty());
    }

    #[test]
    fn tree_lns_respects_ledger_roi_decay_and_mixed_split_reserves_completion() {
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
        let (search_cap, reserve) =
            super::split_mixed_integer_frame_budget(&km, &lp_pol, Some(wu(100_000)))
                .expect("mixed model reserves completion budget");
        assert!(reserve >= wu(25_000) && search_cap <= wu(75_000));

        // After consecutive LNS misses, Tree stage allowance must decay rather than bypassing ledger.
        let mut suite = super::HeurSuite::new(policy::HeurPolicy::default(), lp_pol);
        let rins_slot = heur::ledger::RuleFamily::Rins.slot();
        for _ in 0..4 {
            suite.ledger.record(heur::LedgerDelta::new(
                rins_slot,
                wu(65_536),
                heur::SlotOutcome::NoSolution,
                0,
            ));
        }
        let mut m = metrics::Metrics::default();
        m.record_phase(metrics::Phase::NodeLp, wu(100_000));
        let decayed = suite.ledger.stage_allowance(
            heur::AllowanceRequest {
                slot: rins_slot,
                stage: heur::ExecutionStage::Tree,
                gap: heur::GapStatus::Wide,
                total_node_work_sub_ticks: wu(200_000),
                cumulative_lp_work_sub_ticks: wu(100_000),
                tree_nodes_explored: 16,
                integer_density_per_mille: policy::PerMille::const_clamped(667),
                dual_stagnated: heur::DualStagnationState::Nominal,
                lns_class: heur::LnsClass::Lns,
                lns_useful_sub_ticks: 0,
                tree_lp_axis_sub_ticks: 0,
            },
            &suite.heur_policy,
        );
        assert!(
            decayed.sub_ticks() < wu(16_384),
            "repeated Tree LNS misses must decay allowance below 16k WU (got {})",
            decayed.sub_ticks()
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
                    gap: heur::GapStatus::NoIncumbent,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 0,
                    metrics: &m,
                    stage_budget_sub_ticks: Some(wu(1_024)),
                    cancel: None,
                    selected_rules: Some(&[heur::ledger::RuleFamily::Rounding]),
                    active_slot: 0,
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
        let headroom = super::sibling_completion_cap_sub(&km, &m, None).min(stage_cap);
        let mut outer = clk.push_frame_sub_ticks(stage_cap.saturating_add(headroom));
        let rel = milp_core::space::Relaxed::new(vec![0.4, 0.7, 1.4]);
        let _ = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    gap: heur::GapStatus::NoIncumbent,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 0,
                    metrics: &m,
                    stage_budget_sub_ticks: Some(stage_cap),
                    cancel: None,
                    selected_rules: Some(&[
                        heur::ledger::RuleFamily::Rounding,
                        heur::ledger::RuleFamily::LockFixing,
                        heur::ledger::RuleFamily::Shift,
                    ]),
                    active_slot: 0,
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
            suite
                .ledger
                .slot(heur::ledger::RuleFamily::LockFixing.slot())
                .calls
                > 0,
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
                let cap = super::root_lns_cap_sub_ticks(wu(root_lp), wu(useful));
                assert_eq!(cap, Some(wu((2 * root_lp).max(useful))));
            }
            let cap = super::root_lns_cap_sub_ticks(wu(root_lp), 0).unwrap_or(0);
            assert!(cap > prev);
            prev = cap;
        }
        assert_eq!(super::root_lns_cap_sub_ticks(0, wu(5_000)), None);

        let mut base_pol = policy::HeurPolicy::default();
        base_pol.submip.submip_work_cap = policy::DetBudget::from_ticks(4_096);
        let clamped = super::cap_submip_policy(base_pol, wu(24_000));
        assert_eq!(
            clamped.submip.submip_work_cap.sub_ticks(),
            policy::DetBudget::from_sub_ticks(wu(24_000)).sub_ticks()
        );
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
            super::pre_lp_fixing_submip_cap_sub(&km, &sub_pol),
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
            super::pre_lp_fixing_submip_cap_sub(&sw_km, &sub_pol),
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
        let mut live_lp =
            crate::lp_bridge::session::LpSession::from_kernel_model(&km, lp_pol).expect("live_lp");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut outer = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let root_req = crate::lp_bridge::session::LpRequest::from_policy(&lp_pol)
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
                    gap: heur::GapStatus::NoIncumbent,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 0,
                    metrics: &m,
                    stage_budget_sub_ticks: Some(clock::DetClock::work_units_to_sub_ticks(65_536)),
                    cancel: None,
                    selected_rules: Some(&[
                        heur::ledger::RuleFamily::SetCover,
                        heur::ledger::RuleFamily::FeasibilityPump,
                        heur::ledger::RuleFamily::Dive(heur::ledger::DiveArm::Fractional),
                    ]),
                    active_slot: 0,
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
        let rins_slot = heur::ledger::RuleFamily::Rins.slot();
        suite.pool.insert(
            &km,
            heur::PrimalCandidate {
                values: vec![
                    milp_exact::number::Rational::one(),
                    milp_exact::number::Rational::zero(),
                ],
                objective: milp_exact::number::Rational::one(),
                source: heur::CandidateSource::Rounding,
                slot: heur::ledger::RuleFamily::Rounding.slot(),
            },
        );
        let rel = space::Relaxed::new(vec![0.5_f64, 0.5_f64]);
        let mut m = metrics::Metrics::default();
        m.record_phase(metrics::Phase::NodeLp, wu(1_000_000));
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
                    gap: heur::GapStatus::Wide,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 16,
                    metrics: &m,
                    stage_budget_sub_ticks: Some(wu(2_048)),
                    cancel: None,
                    selected_rules: Some(&[heur::ledger::RuleFamily::Rins]),
                    active_slot: 0,
                },
                &mut clk,
            )
            .expect("tree run ok");
        assert_eq!(suite.ledger.slot(rins_slot).calls, 1);

        // Root LNS miss spending < 8_192 WU records honestly on RuleFamily::Rins.slot().
        let _ = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    gap: heur::GapStatus::Wide,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 0,
                    metrics: &m,
                    stage_budget_sub_ticks: Some(wu(2_048)),
                    cancel: None,
                    selected_rules: Some(&[heur::ledger::RuleFamily::Rins]),
                    active_slot: 0,
                },
                &mut clk,
            )
            .expect("root miss ok");
        assert_eq!(suite.ledger.slot(rins_slot).calls, 2);
        assert_eq!(suite.ledger.slot(rins_slot).consecutive_misses, 2);

        // A larger tree LNS also records on RuleFamily::Rins.slot().
        let _ = suite
            .run_stage(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Tree,
                    model: &km,
                    relaxation: Some(&rel),
                    structure: None,
                    gap: heur::GapStatus::Wide,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 16,
                    metrics: &m,
                    stage_budget_sub_ticks: Some(wu(32_768)),
                    cancel: None,
                    selected_rules: Some(&[heur::ledger::RuleFamily::Rins]),
                    active_slot: 0,
                },
                &mut clk,
            )
            .expect("tree run ok");
        assert_eq!(suite.ledger.slot(rins_slot).calls, 3);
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
        let rins_slot = heur::ledger::RuleFamily::Rins.slot();
        suite.pool.insert(
            &km,
            heur::PrimalCandidate {
                values: vec![
                    milp_exact::number::Rational::one(),
                    milp_exact::number::Rational::zero(),
                ],
                objective: milp_exact::number::Rational::one(),
                source: heur::CandidateSource::Rounding,
                slot: heur::ledger::RuleFamily::Rounding.slot(),
            },
        );

        // Simulate 1st miss at checkpoint 16,384 WU.
        let min_lns = wu(32_768);
        suite.ledger.record(heur::LedgerDelta::new(
            rins_slot,
            min_lns,
            heur::SlotOutcome::NoSolution,
            0,
        ));
        suite
            .ledger
            .record_tree_lp_checkpoint(rins_slot, wu(16_384));

        // Advance NodeLp by 2x base cooldown (65,536 WU) -> total 81,920 WU.
        let mut m = metrics::Metrics::default();
        m.record_phase(metrics::Phase::NodeLp, wu(81_920));

        assert!(suite.ledger.is_tree_slot_due(
            rins_slot,
            wu(81_920),
            true,
            &suite.heur_policy.ledger,
        ));
        let allowance = suite.ledger.stage_allowance(
            heur::AllowanceRequest {
                slot: rins_slot,
                stage: heur::ExecutionStage::Tree,
                gap: heur::GapStatus::Nominal,
                total_node_work_sub_ticks: wu(200_000),
                cumulative_lp_work_sub_ticks: wu(81_920),
                tree_nodes_explored: 20,
                integer_density_per_mille: km.integer_density_per_mille(),
                dual_stagnated: heur::DualStagnationState::Nominal,
                lns_class: heur::LnsClass::Lns,
                lns_useful_sub_ticks: min_lns,
                tree_lp_axis_sub_ticks: wu(81_920),
            },
            &suite.heur_policy,
        );
        assert!(
            allowance.sub_ticks() >= min_lns,
            "Nominal-gap allowance after 1st miss must agree with is_due ({min_lns}), got {}",
            allowance.sub_ticks()
        );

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
                    gap: heur::GapStatus::Nominal,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 20,
                    metrics: &m,
                    stage_budget_sub_ticks: None,
                    cancel: None,
                    selected_rules: Some(&[heur::ledger::RuleFamily::Rins]),
                    active_slot: 0,
                },
                &mut clk,
            )
            .expect("nominal tree LNS run ok");
        assert_eq!(suite.ledger.slot(rins_slot).calls, 2);
        assert_eq!(suite.ledger.tree_lp_checkpoint(rins_slot), wu(81_920));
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
        crate::lp_bridge::session::LpSession,
        Vec<f64>,
        metrics::Metrics,
    ) {
        let mut live_lp =
            crate::lp_bridge::session::LpSession::from_kernel_model(km, lp_pol).expect("live_lp");
        let req = crate::lp_bridge::session::LpRequest::from_policy(&lp_pol)
            .with_bound_mode(policy::BoundEvalMode::SteeringOnly);
        let t0 = clk.spent_sub_ticks();
        let _ = live_lp.solve(req, None, clk).expect("solve ok");
        let root_lp = clk.spent_sub_ticks().saturating_sub(t0).max(1);
        let mut m = metrics::Metrics::default();
        m.record_phase(metrics::Phase::RootLp, root_lp);
        m.merge_lp_cost(lp_cost::LpCostRecord::measured(root_lp, km.total_nnz()));
        let primal = live_lp.primal_iterate().expect("primal");
        (live_lp, primal, m)
    }

    fn root_rounding_on_live_lp(
        suite: &mut super::HeurSuite,
        km: &model::Model,
        rel: &space::Relaxed,
        m: &metrics::Metrics,
        live_lp: &mut crate::lp_bridge::session::LpSession,
        clk: &mut clock::DetClock,
    ) -> Vec<heur::PrimalCandidate> {
        suite
            .run_rules_with_live_lp(
                super::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: km,
                    relaxation: Some(rel),
                    structure: None,
                    gap: heur::GapStatus::NoIncumbent,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 0,
                    metrics: m,
                    stage_budget_sub_ticks: Some(clock::DetClock::work_units_to_sub_ticks(262_144)),
                    cancel: None,
                    selected_rules: Some(&[heur::ledger::RuleFamily::Rounding]),
                    active_slot: 0,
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
        live_lp: &mut crate::lp_bridge::session::LpSession,
        lp_pol: policy::LpBridgePolicy,
        clk: &mut clock::DetClock,
    ) -> u64 {
        let hold = live_lp.hold();
        let basis = live_lp.capture_basis(policy::Switch::On);
        live_lp.load_basis(&basis).expect("load");
        live_lp.settle_owed(clk);
        let req = crate::lp_bridge::session::LpRequest::from_policy(&lp_pol)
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
            m.merge_lp_cost(lp_cost::LpCostRecord::measured(1, km.total_nnz()));
            let seed = super::sibling_completion_cap_sub(&km, &m, None);
            let mut suite = super::HeurSuite::new(policy::HeurPolicy::default(), lp_pol);
            // Each call runs one attempt: (grant, spent, end).
            let mut attempts: Vec<(u64, u64, ledger::AttemptEnd)> = Vec::new();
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
                    attempts.push((grant, spent, ledger::AttemptEnd::Expired));
                } else {
                    let total = suite.completion.grant_sub_ticks(1, 0);
                    attempts.push((
                        grant,
                        total.saturating_sub(invested),
                        ledger::AttemptEnd::Settled,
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
                if end == ledger::AttemptEnd::Expired {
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
                super::sibling_completion_cap_sub(&km, &empty, None),
                clock::DetClock::work_units_to_sub_ticks(nnz.saturating_mul(64))
            );
            for root_lp in [1_u64, 1_000, 1_000_000, 1_u64 << 33] {
                // Before any node: the measured cold root LP, however small or large; the
                // root phase total alone (a warm re-solve after a restart) does not count.
                let mut m = metrics::Metrics::default();
                m.record_phase(metrics::Phase::RootLp, 7);
                m.merge_lp_cost(lp_cost::LpCostRecord::measured(root_lp, km.total_nnz()));
                assert_eq!(super::warm_resolve_cost_sub(&m), None);
                assert_eq!(super::sibling_completion_cap_sub(&km, &m, None), root_lp);
            }
        }
        // After nodes: the mean node-LP solve, without a ceiling.
        let mut delta = metrics::MetricsDelta::new();
        delta.nodes_processed = 4;
        let mut m = metrics::Metrics::default();
        m.merge_delta(&delta);
        m.merge_lp_cost(lp_cost::LpCostRecord::measured(1_000_000, 1));
        m.record_phase(metrics::Phase::NodeLp, 4_000);
        assert_eq!(super::warm_resolve_cost_sub(&m), Some(1_000));
        m.record_phase(metrics::Phase::NodeLp, 1_u64 << 40);
        let km = facility_model(4);
        assert_eq!(
            super::sibling_completion_cap_sub(&km, &m, None),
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
            let partial = |fixed: usize| super::LockFixingPartialFixing {
                seed: None,
                fixed: ids.iter().take(fixed).map(|&c| (c, 0_i64)).collect(),
                free_integers: n,
            };
            let raw = super::pre_lp_fixing_submip_cap_sub(&km, &suite.heur_policy.submip);
            for (stage_budget, spent) in [(None, 0_u64), (Some(raw * 2), raw), (Some(gate), 1)] {
                let req = |stage| super::SuiteStageRequest {
                    stage,
                    model: &km,
                    relaxation: None,
                    structure: None,
                    gap: heur::GapStatus::NoIncumbent,
                    dual_stagnated: heur::DualStagnationState::Nominal,
                    tree_nodes_explored: 0,
                    metrics: &m,
                    stage_budget_sub_ticks: stage_budget,
                    cancel: None,
                    selected_rules: None,
                    active_slot: 0,
                };
                let half = partial(n.div_ceil(2));
                let pre = req(heur::ExecutionStage::PreLp);
                let lock = heur::ledger::RuleFamily::LockFixing;
                let got = suite.lock_fixing_submip_budget(&pre, lock, Some(&half), spent);
                let avail = stage_budget.map_or(raw, |sb| raw.min(sb.saturating_sub(spent)));
                assert_eq!(got, (avail >= gate).then_some(avail), "n = {n}");
                let root = req(heur::ExecutionStage::Root);
                assert_eq!(
                    suite.lock_fixing_submip_budget(&root, lock, Some(&half), spent),
                    None
                );
                let rounding = heur::ledger::RuleFamily::Rounding;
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
            let cap = super::inline_completion_cap_sub(nnz, nnz, big_cap, None);
            assert!(
                cap > prev_cap,
                "nnz={nnz}: completion cap stalled at {cap} <= {prev_cap}"
            );
            prev_cap = cap;
        }
        assert_eq!(
            super::inline_completion_cap_sub(131_072, 131_072, big_cap, None),
            wu(131_072 * 32)
        );

        // Nonzero improvement_ppm across tiny and large objective improvements.
        let best_big = milp_exact::number::Rational::from(100_i64);
        let better_tiny = milp_exact::number::Rational::new(99_999, 1_000).expect("rational");
        assert!(super::ledger::compute_improvement_ppm(Some(&best_big), &better_tiny, None) > 0);
        let better_big = milp_exact::number::Rational::from(50_i64);
        assert_eq!(
            super::ledger::compute_improvement_ppm(Some(&best_big), &better_big, None),
            500_000
        );
        assert_eq!(
            super::ledger::compute_improvement_ppm(Some(&best_big), &best_big, None),
            0
        );
    }
}
