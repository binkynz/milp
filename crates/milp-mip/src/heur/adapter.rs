//! Per-rule [`heur::PrimalHeuristic`] execution adapters and mixed-integer
//! completion-budget utilities shared across heuristic portfolio stages.
//!
//! Dispatches any [`heur::RuleFamily`] against cached kernel structural graphs,
//! shared lowered models, warm LP bases, and optional live simplex sessions
//! while charging deterministic work cleanly via [`milp_core::clock::DetClock`].
//!
//! # References
//!
//! - Timo Berthold (2006). Primal Heuristics for Mixed Integer Programs.
//!   Diploma thesis, Technische Universitat Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis,
//!   Technische Universitat Berlin.

use std::sync::Arc;

use milp_core::{clock, domain};

use crate::heur::{
    dep_graph, dive, interval_sweep, lock_fixing, neighborhood, polish, pool, pump, rapid_clique,
    rounding, set_cover, shift, submip, verify, walk_sat,
};
use crate::kernel::{metrics, model, regime, structure, trail};
use crate::lp_bridge::{basis, direct, session};
use crate::{branch, heur, policy};

pub(crate) struct SharedLpArtifacts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) warm_basis: Option<&'a basis::BasisState>,
    pub(crate) lowered: Option<&'a Arc<direct::LoweredModel>>,
    pub(crate) root_point: Option<&'a [f64]>,
    pub(crate) pseudocosts: Option<&'a branch::PseudocostTable>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) pre_lp_seed: Option<&'a [i64]>,
    pub(crate) live_lp: Option<&'a mut session::LpSession>,
    pub(crate) root_row_duals: Option<&'a [f64]>,
    pub(crate) lp_cost_hint_sub_ticks: Option<u64>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
    pub(crate) incumbent_state: regime::IncumbentState,
}

pub(crate) struct LockFixingPartialFixing {
    pub(crate) seed: Option<Vec<i64>>,
    pub(crate) fixed: Vec<(milp_core::problem::column::Id, i64)>,
    pub(crate) free_integers: usize,
}

pub(crate) struct AdapterRunResult {
    pub(crate) outcome: heur::HeurOutcome,
    pub(crate) skeletons: Vec<verify::PendingSkeleton>,
    pub(crate) lock_fixing_partial: Option<LockFixingPartialFixing>,
    pub(crate) submip_reach: submip::SubMipReach,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct HeurClockMark {
    spent_sub_ticks: u64,
    stats: clock::UnweightedStats,
}

impl HeurClockMark {
    pub(crate) fn start(clk: &clock::DetClock) -> Self {
        Self {
            spent_sub_ticks: clk.spent_sub_ticks(),
            stats: clk.stats(),
        }
    }

    pub(crate) fn finish(self, clk: &clock::DetClock) -> (u64, u64) {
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
        .or_else(|| {
            metrics
                .lp_cost()
                .effective_resolve_sub_ticks(km.total_nnz())
        })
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
        .or_else(|| {
            metrics
                .lp_cost()
                .effective_resolve_sub_ticks(km.total_nnz())
        })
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

pub(crate) fn cap_submip_policy(
    mut base: policy::HeurPolicy,
    cap_sub_ticks: u64,
) -> policy::HeurPolicy {
    let capped_sub = base
        .submip
        .submip_work_cap
        .sub_ticks()
        .min(cap_sub_ticks.max(1));
    base.submip.submip_work_cap = policy::DetBudget::from_sub_ticks(capped_sub);

    base
}

/// Root LNS call cap: twice the root LP, never below one useful call; none before a root LP.
pub(crate) fn root_lns_cap_sub_ticks(root_lp_sub: u64, useful_sub: u64) -> Option<u64> {
    (root_lp_sub > 0).then(|| root_lp_sub.saturating_mul(2).max(useful_sub))
}

/// Per-rule [`heur::PrimalHeuristic`] adapter dispatching any [`heur::RuleFamily`].
#[derive(Clone, Debug)]
pub struct RuleAdapter {
    rule: heur::RuleFamily,
    lp_policy: policy::LpBridgePolicy,
}

impl RuleAdapter {
    /// Creates an adapter for `rule` configured with `lp_policy`.
    #[must_use]
    pub const fn new(rule: heur::RuleFamily, lp_policy: policy::LpBridgePolicy) -> Self {
        Self { rule, lp_policy }
    }

    fn run_with_shared(
        &self,
        st: &structure::Structure,
        pool: &pool::CandidatePool,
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
                incumbent_state: if input.incumbent.is_some() {
                    regime::IncumbentState::Present
                } else {
                    regime::IncumbentState::Absent
                },
            },
            cancel,
            clock,
        )
    }

    fn run_with_basis_outcome(
        &self,
        st: &structure::Structure,
        pool: &pool::CandidatePool,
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
                .map(|r| verify::rational_to_f64(r).unwrap_or(0.0))
                .collect()
        });
        if let Some(inc) = &inc_f64 {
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
            incumbent_state: artifacts.incumbent_state,
        };
        let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();
        let mut lock_fixing_partial: Option<LockFixingPartialFixing> = None;
        let mut submip_reach = submip::SubMipReach::NotRun;

        let frame_budget = Some(input.budget.as_cap().sub_ticks());
        let cand = match self.rule {
            heur::RuleFamily::Rounding => {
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
            heur::RuleFamily::LockFixing => {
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
            heur::RuleFamily::Shift => {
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
            heur::RuleFamily::DepGraph => {
                match dep_graph::run_dep_graph_in_suite(
                    input.model,
                    Some(st),
                    &self.lp_policy,
                    dep_graph::DepGraphSuiteOpts {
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
            heur::RuleFamily::RapidClique => {
                match rapid_clique::run_rapid_clique_in_suite(
                    input.model,
                    Some(st),
                    &self.lp_policy,
                    rapid_clique::RapidCliqueSuiteOpts {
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
            heur::RuleFamily::IntervalSweep => interval_sweep::run_interval_sweep_in_suite(
                input.model,
                Some(st),
                input.relaxation,
                &self.lp_policy,
                interval_sweep::IntervalSweepSuiteOpts {
                    shared_model: artifacts.shared_model,
                    active_slot: artifacts.active_slot,
                },
                cancel,
                frame.clock_mut(),
            )?,
            heur::RuleFamily::SetCover => {
                match set_cover::run_set_cover_in_suite(
                    input.model,
                    Some(st),
                    input.relaxation,
                    &self.lp_policy,
                    set_cover::SetCoverSuiteOpts {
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
            heur::RuleFamily::FeasibilityJump => {
                let relaxed_reserve =
                    if input.stage == heur::ExecutionStage::Root && input.incumbent.is_none() {
                        walk_sat::RelaxedPassReserve::ReserveLpFree
                    } else {
                        walk_sat::RelaxedPassReserve::Full
                    };
                let jump_opts = walk_sat::WalkSatSuiteOpts {
                    cfg: walk_sat::WalkSatConfig::default()
                        .with_frame_budget(frame_budget)
                        .with_lp_cost_hint(artifacts.lp_cost_hint_sub_ticks)
                        .with_relaxed_reserve(relaxed_reserve),
                    local_boxes: artifacts.local_boxes,
                    defer_completion: artifacts.defer_completion,
                    active_slot: artifacts.active_slot,
                    pre_lp_seed: artifacts.pre_lp_seed,
                };
                let outcome = if input.relaxation.is_none()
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
            heur::RuleFamily::CutoffJump => {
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
                        verify::evaluate_level_objective_exact(
                            input.model,
                            artifacts.active_slot,
                            inc,
                        )
                    })
                    .and_then(|r| verify::rational_to_f64(&r))
                    .map_or(0_i64, |v| {
                        verify::round_f64_in_box(
                            domain::Endpoint::Finite(i64::MIN / 4),
                            domain::Endpoint::Finite(i64::MAX / 4),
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
                        pre_lp_seed: None,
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
            heur::RuleFamily::FeasibilityPump => match pump::run_feasibility_pump_with_live_lp(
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
            },
            heur::RuleFamily::Dive(arm) => {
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
            heur::RuleFamily::Rens => match input.relaxation {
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
            heur::RuleFamily::Rins => match (input.relaxation, input.incumbent) {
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
            heur::RuleFamily::Crossover => {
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
            heur::RuleFamily::Dins => match input.relaxation {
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
            heur::RuleFamily::LocalBranching => match input.incumbent {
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
            heur::RuleFamily::Proximity => match input.incumbent {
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
            heur::RuleFamily::Polish => {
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
        pool: &pool::CandidatePool,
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
    fn rule(&self) -> Option<heur::RuleFamily> {
        Some(self.rule)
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
        let pool = pool::CandidatePool::new(4);
        let outcome = self.run_with_shared(&st, &pool, input, None, frame.clock_mut())?;
        let _ = frame.finish();

        Ok(outcome)
    }
}

pub(crate) fn run_with_shared_structures(
    adapter: &RuleAdapter,
    pool: &pool::CandidatePool,
    st: &structure::Structure,
    input: heur::HeurRunInput<'_>,
    artifacts: SharedLpArtifacts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<AdapterRunResult, heur::HeurError> {
    if adapter.rule == heur::RuleFamily::Polish {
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
    if !verify::has_continuous_columns(km) || total == 0 {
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
