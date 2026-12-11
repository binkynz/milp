//! Metered parallel root tasks (`CutLoop`, `DiveWorker`, `AuxLp`) without shape blacklists.

use std::sync::Arc;

use milp_core::{clock, domain, problem, space};
use milp_exact::number;

use crate::branch::{reduced_costs, state};
use crate::cuts::{cut, gomory, pool, round, scheduler, separate, settings};
use crate::heur::{self, suite};
use crate::kernel::metrics;
use crate::lp_bridge::{basis, direct, session, verify};
use crate::policy;
use crate::search;

/// Output returned by a single parallel root task execution ordered canonically by `worker_id`.
pub(crate) struct RootTaskOutput {
    pub(crate) worker_id: clock::WorkerId,
    pub(crate) role: search::RootTaskRole,
    pub(crate) lp_outcome: Option<session::LpOutcome>,
    pub(crate) aux_settlement: Option<basis::AuxSettlement>,
    pub(crate) candidates: Vec<heur::PrimalCandidate>,
    pub(crate) separated_cuts: Vec<cut::Cut>,
    pub(crate) fixings: Vec<reduced_costs::GlobalFixing>,
    pub(crate) ledger: heur::HeuristicLedger,
    pub(crate) metrics_delta: metrics::MetricsDelta,
    pub(crate) clock_delta: clock::ClockDelta,
    pub(crate) primals: Option<Vec<f64>>,
    pub(crate) basis: Option<basis::BasisState>,
    pub(crate) reduced_costs: Option<verify::RawReducedCostBundle>,
}

/// Shared read-only environment passed to all parallel root workers (`Send + Sync`).
pub(crate) struct ParRootEnv {
    pub(crate) ctx: Arc<state::LevelContext>,
    pub(crate) mip_policy: policy::MipPolicy,
    pub(crate) lowered: Arc<direct::LoweredModel>,
    pub(crate) initial_basis: Option<basis::BasisState>,
    pub(crate) root_primals: Option<Vec<f64>>,
    pub(crate) incumbent_bound: Option<number::Rational>,
    pub(crate) round_index: u32,
    pub(crate) worker_stage_budget_sub_ticks: u64,
    pub(crate) global_rem_sub_ticks: Option<u64>,
    pub(crate) root_lp_sub_ticks: u64,
}

impl ParRootEnv {
    fn effective_frame_cap(&self) -> u64 {
        self.global_rem_sub_ticks
            .map_or(self.worker_stage_budget_sub_ticks, |rem| {
                self.worker_stage_budget_sub_ticks.min(rem.max(1))
            })
    }
}

/// Executes the assigned [`search::RootTaskRole`] for `worker_id`, metering setup and solve cleanly.
pub(crate) fn run_root_worker_task(
    worker_id: clock::WorkerId,
    role: search::RootTaskRole,
    env: &ParRootEnv,
    cancel: Option<&clock::CancelToken>,
) -> Result<RootTaskOutput, search::SearchError> {
    let mut clk = clock::DetClock::new(worker_id, env.mip_policy.execution.family_weights());
    let mut delta = metrics::MetricsDelta::new();
    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let prob = &env.ctx.problems.problem;
    let active_level = env.ctx.objective.active_level;

    match role {
        search::RootTaskRole::CutLoop => {
            let mut lp = session::LpSession::from_lowered(
                Arc::clone(&env.lowered),
                env.mip_policy.lp_bridge,
            );
            if active_level.slot() > 0 {
                lp.activate_objective(active_level.slot())?;
            }
            if let Some(ref bas) = env.initial_basis {
                let _ = lp.load_basis_or_adapt(bas);
            }

            let t_lp = clk.spent_sub_ticks();
            let frame_cap = env.effective_frame_cap();
            let mut frame = clk.push_frame_sub_ticks(frame_cap);
            let req = crate::search::root_cuts::root_lp_request(
                &env.mip_policy,
                prob.constraints().len(),
                Some(frame_cap.max(1)),
            );
            let out = lp.solve(req, cancel_atomic, frame.clock_mut())?;
            let _ = frame.finish();
            let lp_delta = clk.spent_sub_ticks().saturating_sub(t_lp);
            delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
            delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_delta);

            let rc_bundle = lp.take_reduced_costs();
            let bas = Some(lp.capture_basis(env.mip_policy.search.lex_hold.carry_warm_basis));
            let mut primals = lp.primal_iterate();
            let mut separated_cuts = Vec::new();
            let fixings = Vec::new();

            if let session::LpOutcome::Optimal {
                primal: ref opt_p, ..
            } = out
            {
                primals = Some(opt_p.clone());

                if env.mip_policy.cuts.enabled.is_on() {
                    let t_cut = clk.spent_sub_ticks();
                    let cut_settings = settings::CutSettings::from_policy(env.mip_policy.cuts);
                    let col_sides = crate::cuts::exact::read_session_col_bound_sides(prob, &lp);
                    let row_sides = crate::cuts::exact::read_session_row_bound_sides(prob, &lp);
                    let model_ctx = separate::ModelContext::new(prob, &env.ctx.problems.structure);
                    let relax_state = separate::RelaxationState::new(&col_sides, &row_sides, opt_p);
                    let scope = separate::SeparationScope::root(
                        env.ctx.objective.base_validity,
                        active_level,
                    );
                    let mut local_pool = pool::CutPool::with_capacity(
                        cut_settings.policy.pool_capacity.get() as usize,
                    );
                    let budget = scheduler::RoundBudget::new(
                        cut_settings.policy.budget_cuts_cap.get() as usize,
                        cut_settings.policy.budget_nnz_mult.get() as usize
                            * prob.columns().len().max(1),
                        env.worker_stage_budget_sub_ticks,
                    );
                    let round_driver = round::CutRound::new(env.mip_policy.cuts);
                    let rem_cut_cap = frame_cap.saturating_sub(t_cut);
                    let mapping = gomory::TableauRowMapping::empty();
                    let tableau = round::TableauInput {
                        session: &mut lp,
                        mapping: &mapping,
                    };
                    let mut cut_frame = clk.push_frame_sub_ticks(rem_cut_cap);
                    let _c_out = round_driver.run(
                        round::CutRoundInput::new(
                            model_ctx,
                            relax_state,
                            scope,
                            budget,
                            cut_settings,
                        )
                        .with_cancel(cancel),
                        &[],
                        Some(tableau),
                        &mut local_pool,
                        cut_frame.clock_mut(),
                    );
                    let _ = cut_frame.finish();
                    for entry in local_pool.iter() {
                        if accept_nonbin_cut(prob, &entry.cut, &env.mip_policy.search.par_root) {
                            separated_cuts.push(entry.cut.clone());
                        }
                    }
                    delta.record_phase_elapsed(metrics::Phase::RootCuts, t_cut, &clk);
                }
            }

            let clk_delta = clk.take_delta();
            Ok(RootTaskOutput {
                worker_id,
                role,
                lp_outcome: Some(out),
                aux_settlement: None,
                candidates: Vec::new(),
                separated_cuts,
                fixings,
                ledger: heur::HeuristicLedger::new(),
                metrics_delta: delta,
                clock_delta: clk_delta,
                primals,
                basis: bas,
                reduced_costs: rc_bundle,
            })
        }
        search::RootTaskRole::AuxLp => {
            // Meter auxiliary LP creation and solve strictly with DetClock frames without dimension blacklists.
            let t_setup = clk.spent_sub_ticks();
            let mut frame = clk.push_frame_sub_ticks(env.effective_frame_cap());
            let mut aux = session::LpSession::from_lowered(
                Arc::clone(&env.lowered),
                alternate_aux_lp_policy(env.mip_policy.lp_bridge, env.round_index),
            );
            if active_level.slot() > 0 {
                aux.activate_objective(active_level.slot())?;
            }
            let mut req = session::LpRequest::from_policy(&env.mip_policy.lp_bridge)
                .with_reduced_costs(policy::Switch::On);
            let cap = clock::QuantizedCap::from_sub_ticks(env.worker_stage_budget_sub_ticks);
            req.work = policy::DetBudget::from_sub_ticks(cap.sub_ticks().max(1));
            let out = aux.solve(req, cancel_atomic, frame.clock_mut())?;
            let _ = frame.finish();
            let total_spent = clk.spent_sub_ticks();
            let aux_rc = aux.take_reduced_costs();
            let settlement = aux.build_aux_settlement(&out, total_spent);
            let lp_delta = clk.spent_sub_ticks().saturating_sub(t_setup);
            delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
            delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_delta);
            let primals = if let session::LpOutcome::Optimal { primal: ref p, .. } = out {
                Some(p.clone())
            } else {
                None
            };
            let bas = Some(aux.capture_basis(env.mip_policy.search.lex_hold.carry_warm_basis));

            let clk_delta = clk.take_delta();
            Ok(RootTaskOutput {
                worker_id,
                role,
                lp_outcome: Some(out),
                aux_settlement: settlement,
                candidates: Vec::new(),
                separated_cuts: Vec::new(),
                fixings: Vec::new(),
                ledger: heur::HeuristicLedger::new(),
                metrics_delta: delta,
                clock_delta: clk_delta,
                primals,
                basis: bas,
                reduced_costs: aux_rc,
            })
        }
        search::RootTaskRole::DiveWorker => {
            let t_heur = clk.spent_sub_ticks();
            let heur_cap_ticks = if env.incumbent_bound.is_none() {
                512
            } else {
                256
            };
            let heur_cap = env
                .effective_frame_cap()
                .min(policy::DetBudget::from_ticks(heur_cap_ticks).sub_ticks());
            let mut frame = clk.push_frame_sub_ticks(heur_cap.max(1));
            let mut suite_driver =
                suite::HeurSuite::new(env.mip_policy.heur, env.mip_policy.lp_bridge);
            suite_driver.set_lowered_model(Some(Arc::clone(&env.lowered)));
            suite_driver.set_warm_basis(env.initial_basis.clone());
            let relaxed = env
                .root_primals
                .as_ref()
                .map(|vals| space::Relaxed::new(vals.clone()));
            let gap = if env.incumbent_bound.is_some() {
                heur::GapStatus::Nominal
            } else {
                heur::GapStatus::NoIncumbent
            };
            let explicit_rules = root_worker_rule_slice(
                worker_id,
                env.round_index,
                env.incumbent_bound.is_some(),
                relaxed.is_some(),
            );
            let mut m_snap = metrics::Metrics::new();
            m_snap.record_phase(metrics::Phase::RootLp, env.root_lp_sub_ticks);
            let stage_req = suite::SuiteStageRequest {
                stage: heur::ExecutionStage::Root,
                model: &env.ctx.problems.kernel_model,
                relaxation: relaxed.as_ref(),
                structure: Some(&env.ctx.problems.structure),
                gap,
                dual_stagnated: heur::DualStagnationState::Nominal,
                tree_nodes_explored: 0,
                metrics: &m_snap,
                stage_budget_sub_ticks: Some(heur_cap.max(1)),
                cancel,
                selected_rules: Some(explicit_rules),
            };
            let candidates = suite_driver.run_stage(stage_req, frame.clock_mut())?;
            let _ = frame.finish();
            let spent = clk.spent_sub_ticks().saturating_sub(t_heur);
            let sw = suite_driver.last_stage_work();
            delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, spent);
            delta.heur_lp_sub_ticks = delta.heur_lp_sub_ticks.saturating_add(sw.heur_lp_sub_ticks);
            let mut ledger = suite_driver.ledger;
            let outcome = if candidates.is_empty() {
                heur::SlotOutcome::NoSolution
            } else {
                heur::SlotOutcome::FoundSolution
            };
            ledger.record(heur::LedgerDelta::new(
                policy::HeuristicSlot::GLOBAL,
                spent,
                outcome,
                0,
            ));

            let clk_delta = clk.take_delta();
            Ok(RootTaskOutput {
                worker_id,
                role,
                lp_outcome: None,
                aux_settlement: None,
                candidates,
                separated_cuts: Vec::new(),
                fixings: Vec::new(),
                ledger,
                metrics_delta: delta,
                clock_delta: clk_delta,
                primals: None,
                basis: None,
                reduced_costs: None,
            })
        }
    }
}

/// Checks the non-binary coefficient dynamism cut guard (`nonbin_cut_guard`, `nonbin_cut_max_shift`).
pub(crate) fn accept_nonbin_cut(
    problem: &problem::Problem,
    candidate_cut: &cut::Cut,
    par_root: &policy::ParRootPolicy,
) -> bool {
    if par_root.nonbin_cut_guard.is_off() {
        return true;
    }
    let has_nonbin = candidate_cut
        .terms()
        .iter()
        .any(|&(col, _)| problem.columns().get(col).is_some_and(|c| !c.is_binary()));
    if !has_nonbin {
        return true;
    }

    let max_ratio = 1_u128 << u32::from(par_root.nonbin_cut_max_shift.get().min(60));
    match candidate_cut.dynamism() {
        Some(dyn_ratio) => dyn_ratio <= max_ratio,
        None => true,
    }
}

fn root_worker_rule_slice(
    worker_id: clock::WorkerId,
    round_index: u32,
    has_incumbent: bool,
    has_lp: bool,
) -> &'static [heur::ledger::RuleFamily] {
    if round_index.is_multiple_of(2) || !has_lp {
        let idx_adj = worker_id.index().saturating_sub(1);
        let constructive_slot = idx_adj.saturating_add(round_index as usize) % 3;
        return match constructive_slot {
            0 => {
                if has_lp {
                    &[
                        heur::ledger::RuleFamily::Rounding,
                        heur::ledger::RuleFamily::SetCover,
                        heur::ledger::RuleFamily::LockFixing,
                        heur::ledger::RuleFamily::Shift,
                    ]
                } else {
                    &[
                        heur::ledger::RuleFamily::SetCover,
                        heur::ledger::RuleFamily::LockFixing,
                        heur::ledger::RuleFamily::Shift,
                    ]
                }
            }
            1 => {
                if has_incumbent {
                    &[
                        heur::ledger::RuleFamily::CutoffJump,
                        heur::ledger::RuleFamily::Rins,
                        heur::ledger::RuleFamily::Dins,
                    ]
                } else {
                    &[heur::ledger::RuleFamily::FeasibilityJump]
                }
            }
            _ => {
                if has_incumbent {
                    &[
                        heur::ledger::RuleFamily::FeasibilityPump,
                        heur::ledger::RuleFamily::Dive(heur::ledger::DiveArm::Fractional),
                    ]
                } else if has_lp {
                    &[
                        heur::ledger::RuleFamily::FeasibilityPump,
                        heur::ledger::RuleFamily::Dive(heur::ledger::DiveArm::Coefficient),
                        heur::ledger::RuleFamily::Rens,
                        heur::ledger::RuleFamily::DepGraph,
                        heur::ledger::RuleFamily::RapidClique,
                    ]
                } else {
                    &[
                        heur::ledger::RuleFamily::FeasibilityPump,
                        heur::ledger::RuleFamily::IntervalSweep,
                        heur::ledger::RuleFamily::DepGraph,
                        heur::ledger::RuleFamily::RapidClique,
                    ]
                }
            }
        };
    }

    let arm_idx =
        (worker_id.index().saturating_add(round_index as usize)) % heur::ledger::DiveArm::ALL.len();
    let arm_rule: &'static [heur::ledger::RuleFamily] = match arm_idx {
        0 => &[heur::ledger::RuleFamily::Dive(
            heur::ledger::DiveArm::Fractional,
        )],
        1 => &[heur::ledger::RuleFamily::Dive(
            heur::ledger::DiveArm::Coefficient,
        )],
        2 => &[heur::ledger::RuleFamily::Dive(
            heur::ledger::DiveArm::VectorLength,
        )],
        3 => &[heur::ledger::RuleFamily::Dive(
            heur::ledger::DiveArm::Linesearch,
        )],
        4 => &[heur::ledger::RuleFamily::Dive(
            heur::ledger::DiveArm::Guided,
        )],
        5 => &[heur::ledger::RuleFamily::Dive(
            heur::ledger::DiveArm::BasisRoom,
        )],
        6 => &[heur::ledger::RuleFamily::Dive(
            heur::ledger::DiveArm::Conflict,
        )],
        _ => &[heur::ledger::RuleFamily::Dive(
            heur::ledger::DiveArm::Pseudocost,
        )],
    };
    if has_incumbent && round_index.is_multiple_of(2) {
        match worker_id.index() % 3 {
            0 => &[heur::ledger::RuleFamily::Rins],
            1 => &[heur::ledger::RuleFamily::Crossover],
            _ => &[heur::ledger::RuleFamily::LocalBranching],
        }
    } else {
        arm_rule
    }
}

fn alternate_aux_lp_policy(
    mut base: policy::LpBridgePolicy,
    round_index: u32,
) -> policy::LpBridgePolicy {
    base.scaling = match round_index % 2 {
        0 => policy::ScalingMode::Equilibrated,
        _ => policy::ScalingMode::BoxRow,
    };
    base.crash = match round_index % 3 {
        0 => policy::CrashMode::Auto,
        1 => policy::CrashMode::Triangular,
        _ => policy::CrashMode::Off,
    };

    base
}

/// Counts non-fixed columns already tightened to fixed bounds in `fixings` (or global boxes) for
/// root restart triggering (`restart_fixing_ratio_per_mille`, `restart_fixing_minor_per_mille`,
/// `restart_fixing_minor_offset`).
pub(crate) fn should_trigger_root_fixing_restart(
    problem: &problem::Problem,
    fixings: &reduced_costs::GlobalFixingTable,
    par_root: &policy::ParRootPolicy,
) -> bool {
    let total_int = problem
        .columns()
        .iter()
        .filter(|(_, c)| {
            c.integrality() == problem::column::Integrality::Integer
                && !c.finite().is_some_and(domain::Bounds::is_fixed)
        })
        .count();
    if total_int == 0 || fixings.is_empty() {
        return false;
    }

    let fixed_count = fixings.len();
    let ratio_pm = u32::try_from(fixed_count.saturating_mul(1_000) / total_int).unwrap_or(1_000);
    if ratio_pm >= par_root.restart_fixing_ratio_per_mille.get() {
        return true;
    }

    let minor_threshold = (total_int.saturating_mul(
        usize::try_from(par_root.restart_fixing_minor_per_mille.get()).unwrap_or(0),
    ) / 1_000)
        .saturating_add(usize::try_from(par_root.restart_fixing_minor_offset.get()).unwrap_or(0));

    fixed_count >= minor_threshold.max(1)
}
