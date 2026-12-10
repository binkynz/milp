//! Portfolio orchestration, [`heur::PrimalHeuristic`] adapters, and stage
//! scheduling unifying all 25 rule families across `PreLp`, `Root`, `Tree`,
//! and `Polish` execution phases.

use milp_core::{clock, problem, space};

use crate::heur::{
    dep_graph, dive, interval_sweep, ledger, lock_fixing, neighborhood, polish, pump, rapid_clique,
    rounding, set_cover, shift, walk_sat,
};
use crate::kernel::{metrics, model, structure};
use crate::lp_bridge::basis;
use crate::{heur, policy};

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
        self.run_with_basis(st, pool, input, None, cancel, clock)
    }

    fn run_with_basis(
        &self,
        st: &structure::Structure,
        pool: &ledger::CandidatePool,
        input: heur::HeurRunInput<'_>,
        warm_basis: Option<&basis::BasisState>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<heur::HeurOutcome, heur::HeurError> {
        let mut frame = clock.push_frame(input.budget.as_cap());
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            let _ = frame.finish();
            return Ok(heur::HeurOutcome::NoCandidate);
        }

        let inc_f64: Option<Vec<f64>> = input.incumbent.map(|vals| {
            vals.iter()
                .map(|r| crate::heur::verify::rational_to_f64(r).unwrap_or(0.0))
                .collect()
        });

        let cand = match self.rule {
            ledger::RuleFamily::Rounding => rounding::run_rounding(
                input.model,
                Some(st),
                input.relaxation,
                &self.lp_policy,
                input.stage,
                cancel,
                frame.clock_mut(),
            )?,
            ledger::RuleFamily::LockFixing => {
                match lock_fixing::run_lock_fixing(
                    input.model,
                    Some(st),
                    &self.lp_policy,
                    cancel,
                    frame.clock_mut(),
                )? {
                    lock_fixing::LockFixingOutcome::Candidate(c) => Some(c),
                    lock_fixing::LockFixingOutcome::Partial(_)
                    | lock_fixing::LockFixingOutcome::Unsolved => None,
                }
            }
            ledger::RuleFamily::Shift => shift::run_shift(
                input.model,
                Some(st),
                input.relaxation,
                &self.lp_policy,
                shift::ShiftConfig::default(),
                cancel,
                frame.clock_mut(),
            )?,
            ledger::RuleFamily::DepGraph => dep_graph::run_dep_graph(
                input.model,
                Some(st),
                &self.lp_policy,
                dep_graph::DepGraphConfig::default(),
                cancel,
                frame.clock_mut(),
            )?,
            ledger::RuleFamily::RapidClique => rapid_clique::run_rapid_clique(
                input.model,
                Some(st),
                &self.lp_policy,
                rapid_clique::RapidCliqueConfig::default(),
                cancel,
                frame.clock_mut(),
            )?,
            ledger::RuleFamily::IntervalSweep => interval_sweep::run_interval_sweep(
                input.model,
                Some(st),
                input.relaxation,
                &self.lp_policy,
                interval_sweep::IntervalSweepConfig::default(),
                cancel,
                frame.clock_mut(),
            )?,
            ledger::RuleFamily::SetCover => set_cover::run_set_cover(
                input.model,
                Some(st),
                input.relaxation,
                &self.lp_policy,
                set_cover::SetCoverConfig::default(),
                cancel,
                frame.clock_mut(),
            )?,
            ledger::RuleFamily::FeasibilityJump => walk_sat::run_walk_sat(
                input.model,
                Some(st),
                input.relaxation,
                &self.lp_policy,
                walk_sat::WalkSatConfig::default(),
                cancel,
                frame.clock_mut(),
            )?,
            ledger::RuleFamily::CutoffJump => {
                let target = input
                    .incumbent
                    .map(|inc| {
                        crate::heur::verify::evaluate_level_objective_exact(input.model, 0, inc)
                    })
                    .and_then(|r| crate::heur::verify::rational_to_f64(&r))
                    .map_or(0_i64, |v| {
                        crate::heur::verify::round_f64_in_box(
                            milp_core::domain::Endpoint::Finite(i64::MIN / 4),
                            milp_core::domain::Endpoint::Finite(i64::MAX / 4),
                            v - 1.0,
                        )
                    });
                walk_sat::run_walk_sat(
                    input.model,
                    Some(st),
                    input.relaxation,
                    &self.lp_policy,
                    walk_sat::WalkSatConfig {
                        mode: walk_sat::WalkSatMode::Cutoff {
                            target_objective: target,
                        },
                        ..Default::default()
                    },
                    cancel,
                    frame.clock_mut(),
                )?
            }
            ledger::RuleFamily::FeasibilityPump => pump::run_feasibility_pump(
                input.model,
                Some(st),
                pump::PumpRequest {
                    relaxation: input.relaxation,
                    heur_policy: input.policy,
                    lp_policy: &self.lp_policy,
                    warm_basis,
                    cfg: pump::PumpConfig::default(),
                },
                cancel,
                frame.clock_mut(),
            )?,
            ledger::RuleFamily::Dive(arm) => dive::run_dive(
                input.model,
                Some(st),
                dive::DiveRequest {
                    arm,
                    relaxation: input.relaxation,
                    incumbent_f64: inc_f64.as_deref(),
                    heur_policy: input.policy,
                    lp_policy: &self.lp_policy,
                    warm_basis,
                    cfg: dive::DiveConfig::default(),
                },
                cancel,
                frame.clock_mut(),
            )?,
            ledger::RuleFamily::Rens => match input.relaxation {
                Some(rel) => neighborhood::run_rens(
                    input.model,
                    rel,
                    input.policy,
                    &self.lp_policy,
                    cancel,
                    frame.clock_mut(),
                )?,
                None => None,
            },
            ledger::RuleFamily::Rins => match (input.relaxation, input.incumbent) {
                (Some(rel), Some(inc)) => neighborhood::run_rins(
                    input.model,
                    rel,
                    inc,
                    input.policy,
                    &self.lp_policy,
                    cancel,
                    frame.clock_mut(),
                )?,
                _ => None,
            },
            ledger::RuleFamily::Crossover => match input.incumbent {
                Some(inc) => {
                    let partner = pool
                        .diverse_partner(input.model)
                        .map_or(inc, |p| p.candidate.values.as_slice());
                    neighborhood::run_crossover(
                        input.model,
                        inc,
                        partner,
                        input.policy,
                        &self.lp_policy,
                        cancel,
                        frame.clock_mut(),
                    )?
                }
                None => None,
            },
            ledger::RuleFamily::Dins => match input.relaxation {
                Some(rel) => neighborhood::run_dins(
                    input.model,
                    rel,
                    pool,
                    input.policy,
                    &self.lp_policy,
                    cancel,
                    frame.clock_mut(),
                )?,
                None => None,
            },
            ledger::RuleFamily::LocalBranching => match input.incumbent {
                Some(inc) => neighborhood::run_local_branching(
                    input.model,
                    inc,
                    8,
                    input.policy,
                    &self.lp_policy,
                    cancel,
                    frame.clock_mut(),
                )?,
                None => None,
            },
            ledger::RuleFamily::Proximity => match input.incumbent {
                Some(inc) => neighborhood::run_proximity(
                    input.model,
                    inc,
                    input.policy,
                    &self.lp_policy,
                    cancel,
                    frame.clock_mut(),
                )?,
                None => None,
            },
            ledger::RuleFamily::Polish => polish::run_polish(
                input.model,
                polish::PolishRequest {
                    pool,
                    incumbent: input.incumbent,
                    heur_policy: input.policy,
                    lp_policy: &self.lp_policy,
                    cfg: polish::PolishConfig::default(),
                },
                cancel,
                frame.clock_mut(),
            )?,
        };

        let _ = frame.finish();
        let _ = input.metrics;

        Ok(match cand {
            Some(c) => heur::HeurOutcome::Candidate(c),
            None => heur::HeurOutcome::NoCandidate,
        })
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
    /// Sliding-window UCB1 / round-robin bandit selecting LP diving arms.
    pub bandit: ledger::DiveBandit,
    /// Deterministic ranked incumbent pool feeding LNS and polish heuristics.
    pub pool: ledger::CandidatePool,
    /// Validated heuristic suite configuration.
    pub heur_policy: policy::HeurPolicy,
    /// Validated LP bridge policy for simplex dives and completions.
    pub lp_policy: policy::LpBridgePolicy,
    warm_basis: Option<basis::BasisState>,
    lns_cursor: usize,
    last_stage_work: StageWorkSummary,
}

impl HeurSuite {
    /// Constructs a heuristic portfolio suite backed by `heur_policy` and `lp_policy`.
    #[must_use]
    pub fn new(heur_policy: policy::HeurPolicy, lp_policy: policy::LpBridgePolicy) -> Self {
        Self {
            ledger: heur::HeuristicLedger::new(),
            bandit: ledger::DiveBandit::from_policy(&heur_policy.dive_and_pump),
            pool: ledger::CandidatePool::new(8),
            heur_policy,
            lp_policy,
            warm_basis: None,
            lns_cursor: 0,
            last_stage_work: StageWorkSummary::default(),
        }
    }

    /// Returns the work breakdown recorded by the most recent [`HeurSuite::run_stage`] call.
    #[must_use]
    pub const fn last_stage_work(&self) -> StageWorkSummary {
        self.last_stage_work
    }

    /// Attaches an optional pre-cut warm LP basis used to initialize simplex dives and pumps.
    pub fn set_warm_basis(&mut self, warm_basis: Option<basis::BasisState>) {
        self.warm_basis = warm_basis;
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

        let rules = match req.selected_rules {
            Some(explicit) => explicit.to_vec(),
            None => self.select_rules_for_stage(
                req.stage,
                has_incumbent,
                has_local_inc,
                req.gap,
                req.relaxation.is_some(),
                req.tree_nodes_explored,
            ),
        };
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

        let int_density = compute_integer_density_per_mille(req.model);
        let mut discovered = Vec::new();
        let total_rules = rules.len();
        let mut stage_spent: u64 = 0;

        for (idx, rule) in rules.into_iter().enumerate() {
            if clock.is_frame_expired() || clock::CancelToken::any_cancelled(req.cancel) {
                break;
            }
            let raw_allowance = self.ledger.stage_allowance(
                heur::AllowanceRequest {
                    slot: rule.slot(),
                    stage: req.stage,
                    gap: req.gap,
                    total_node_work_sub_ticks: req.metrics.total_phase_sub_ticks(),
                    cumulative_lp_work_sub_ticks: req
                        .metrics
                        .phase_sub_ticks(metrics::Phase::RootLp)
                        .saturating_add(req.metrics.phase_sub_ticks(metrics::Phase::NodeLp)),
                    tree_nodes_explored: req.tree_nodes_explored,
                    integer_density_per_mille: int_density,
                    dual_stagnated: req.dual_stagnated,
                    lns_class: rule.lns_class(),
                },
                &self.heur_policy,
            );
            let is_jump_post_lp = req.stage == heur::ExecutionStage::Root
                && req.relaxation.is_some()
                && matches!(
                    rule,
                    ledger::RuleFamily::FeasibilityJump | ledger::RuleFamily::CutoffJump
                );
            let nnz = req.model.total_nnz().max(1);
            let root_size_cap = if req.stage == heur::ExecutionStage::Root {
                let root_lp_sub = req.metrics.phase_sub_ticks(metrics::Phase::RootLp);
                let nnz_u64 = u64::try_from(nnz).unwrap_or(u64::MAX);
                let nnz_sub = nnz_u64
                    .saturating_mul(2_048)
                    .saturating_add(nnz_u64.saturating_mul(nnz_u64))
                    .max(524_288);
                if is_jump_post_lp {
                    Some(nnz_sub)
                } else {
                    Some(root_lp_sub.saturating_mul(2).max(nnz_sub.saturating_mul(2)))
                }
            } else {
                None
            };
            let allowance = if let Some(stage_cap) = req.stage_budget_sub_ticks {
                let rem_stage = stage_cap.saturating_sub(stage_spent);
                if rem_stage == 0 {
                    break;
                }
                let rules_left = u64::try_from(total_rules.saturating_sub(idx))
                    .unwrap_or(1)
                    .max(1);
                let fair_cap = (rem_stage / rules_left).max(1);
                let combined = root_size_cap.map_or(fair_cap, |sc| fair_cap.min(sc));
                policy::DetBudget::from_sub_ticks(raw_allowance.sub_ticks().min(combined))
            } else if let Some(sc) = root_size_cap {
                policy::DetBudget::from_sub_ticks(raw_allowance.sub_ticks().min(sc))
            } else {
                raw_allowance
            };
            if allowance.sub_ticks() == 0 {
                continue;
            }

            let mut frame = clock.push_frame(allowance.as_cap());
            let adapter = RuleAdapter::new(rule, self.lp_policy);
            let inc_slice = self.pool.best().map(|b| b.candidate.values.as_slice());

            let run_input = heur::HeurRunInput {
                stage: req.stage,
                model: req.model,
                relaxation: req.relaxation,
                incumbent: inc_slice,
                policy: &self.heur_policy,
                budget: allowance,
                metrics: req.metrics,
            };

            let cand = run_with_shared_structures(
                &adapter,
                &self.pool,
                st,
                run_input,
                self.warm_basis.as_ref(),
                req.cancel,
                frame.clock_mut(),
            )?;
            let spent = frame.finish();
            stage_spent = stage_spent.saturating_add(spent);
            self.last_stage_work.total_sub_ticks =
                self.last_stage_work.total_sub_ticks.saturating_add(spent);
            let is_sub_mip = rule.lns_class() == heur::LnsClass::Lns;
            if is_sub_mip {
                self.last_stage_work.sub_mip_sub_ticks =
                    self.last_stage_work.sub_mip_sub_ticks.saturating_add(spent);
            }
            if is_sub_mip
                || matches!(
                    rule,
                    ledger::RuleFamily::FeasibilityPump | ledger::RuleFamily::Dive(_)
                )
            {
                self.last_stage_work.heur_lp_sub_ticks =
                    self.last_stage_work.heur_lp_sub_ticks.saturating_add(spent);
            }

            let outcome = if let Some(c) = cand {
                let inserted = self.pool.insert(req.model, c.clone());
                if let ledger::RuleFamily::Dive(arm) = rule {
                    let reward = if inserted { 1_000_000 } else { 200_000 };
                    self.bandit.record_outcome(arm, reward, spent);
                }
                if inserted {
                    discovered.push(c);
                    heur::SlotOutcome::FoundSolution
                } else {
                    heur::SlotOutcome::NoSolution
                }
            } else {
                if let ledger::RuleFamily::Dive(arm) = rule {
                    self.bandit.record_outcome(arm, 0, spent);
                }
                heur::SlotOutcome::NoSolution
            };

            self.ledger.record(heur::LedgerDelta {
                slot: rule.slot(),
                work_spent_sub_ticks: spent,
                outcome,
                improvement_ppm: 0,
            });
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
        tree_nodes_explored: u64,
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
                    if let Some(arm) = self.bandit.select_arm(u8::MAX) {
                        out.push(ledger::RuleFamily::Dive(arm));
                    }
                    out.extend_from_slice(&[
                        ledger::RuleFamily::CutoffJump,
                        ledger::RuleFamily::Rins,
                        ledger::RuleFamily::Crossover,
                        ledger::RuleFamily::Dins,
                        ledger::RuleFamily::LocalBranching,
                    ]);
                } else {
                    out.extend_from_slice(&[
                        ledger::RuleFamily::LockFixing,
                        ledger::RuleFamily::FeasibilityJump,
                        ledger::RuleFamily::FeasibilityPump,
                    ]);
                    if let Some(arm) = self.bandit.select_arm(u8::MAX) {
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
                let run_rounding = has_lp
                    && (!has_incumbent
                        || tree_nodes_explored <= 8
                        || tree_nodes_explored.is_multiple_of(8));
                if run_rounding {
                    out.push(ledger::RuleFamily::Rounding);
                }
                let run_jump = if has_incumbent {
                    gap == heur::GapStatus::Wide && tree_nodes_explored.is_multiple_of(16)
                } else {
                    tree_nodes_explored.is_multiple_of(8)
                };
                if run_jump {
                    out.push(if has_incumbent {
                        ledger::RuleFamily::CutoffJump
                    } else {
                        ledger::RuleFamily::FeasibilityJump
                    });
                }
                let run_dive = if has_incumbent {
                    gap == heur::GapStatus::Wide && tree_nodes_explored.is_multiple_of(32)
                } else {
                    tree_nodes_explored == 0 || tree_nodes_explored.is_multiple_of(8)
                };
                if run_dive && let Some(arm) = self.bandit.select_arm(u8::MAX) {
                    out.push(ledger::RuleFamily::Dive(arm));
                }
                let run_lns = tree_nodes_explored > 0 && tree_nodes_explored.is_multiple_of(32);
                let lns_ring: &[ledger::RuleFamily] = if !run_lns {
                    &[]
                } else if has_incumbent {
                    if has_local_inc {
                        &[
                            ledger::RuleFamily::Rins,
                            ledger::RuleFamily::Crossover,
                            ledger::RuleFamily::Dins,
                            ledger::RuleFamily::LocalBranching,
                            ledger::RuleFamily::Proximity,
                        ]
                    } else {
                        &[]
                    }
                } else if has_lp {
                    &[ledger::RuleFamily::Rens]
                } else {
                    &[]
                };
                if !lns_ring.is_empty() {
                    let pick = self.lns_cursor % lns_ring.len();
                    self.lns_cursor = (self.lns_cursor + 1) % lns_ring.len();
                    if let Some(&lns_rule) = lns_ring.get(pick) {
                        out.push(lns_rule);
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
}

fn run_with_shared_structures(
    adapter: &RuleAdapter,
    pool: &ledger::CandidatePool,
    st: &structure::Structure,
    input: heur::HeurRunInput<'_>,
    warm_basis: Option<&basis::BasisState>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let outcome = if adapter.rule == ledger::RuleFamily::Polish {
        let cand = polish::run_polish(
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
        match cand {
            Some(c) => heur::HeurOutcome::Candidate(c),
            None => heur::HeurOutcome::NoCandidate,
        }
    } else {
        adapter.run_with_basis(st, pool, input, warm_basis, cancel, clock)?
    };

    Ok(match outcome {
        heur::HeurOutcome::Candidate(c) => Some(c),
        heur::HeurOutcome::Multiple(mut list) => list.pop(),
        heur::HeurOutcome::NoCandidate => None,
    })
}

fn compute_integer_density_per_mille(km: &model::Model) -> policy::PerMille {
    let total = km.num_cols();
    if total == 0 {
        return policy::PerMille::ZERO;
    }
    let ints = km
        .columns()
        .iter()
        .filter(|s| s.integrality == problem::column::Integrality::Integer)
        .count();
    let ratio = u32::try_from((ints.saturating_mul(1_000)) / total).unwrap_or(1_000);

    policy::PerMille::const_clamped(ratio)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, space};

    use crate::kernel::{metrics, model};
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
            32,
        );
        assert!(!tree_with_gap.contains(&heur::ledger::RuleFamily::Rens));
        assert!(rel.width() == 5);
    }
}
