//! Metered parallel root tasks (`CutLoop`, `DiveWorker`, `AuxLp`) without shape blacklists.

use std::sync::Arc;

use milp_core::{clock, domain, problem, space};
use milp_exact::number;

use crate::branch::{reduced_costs, state};
use crate::cuts::cut;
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
    pub(crate) lp_session: Option<Box<session::LpSession>>,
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

    /// Remaining global work as a stop cap: it ends a task's frame at the limit without
    /// entering the budget the task plans against.
    fn stop_cap(&self) -> Option<u64> {
        self.global_rem_sub_ticks.map(|rem| rem.max(1))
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
            let separated_cuts = Vec::new();
            let fixings = Vec::new();

            if let session::LpOutcome::Optimal {
                primal: ref opt_p, ..
            } = out
            {
                primals = Some(opt_p.clone());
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
                lp_session: Some(Box::new(lp)),
            })
        }
        search::RootTaskRole::AuxLp => {
            // Meter auxiliary LP creation and solve strictly with DetClock frames without dimension blacklists.
            let t_setup = clk.spent_sub_ticks();
            let aux_cap = aux_lp_budget_sub_ticks(env.worker_stage_budget_sub_ticks);
            let frame_cap = aux_cap.min(env.worker_stage_budget_sub_ticks).max(1);
            let mut frame = clk.push_bounded_frame_sub_ticks(frame_cap, env.stop_cap());
            let mut aux = session::LpSession::from_lowered(
                Arc::clone(&env.lowered),
                alternate_aux_lp_policy(env.mip_policy.lp_bridge, env.round_index),
            );
            if active_level.slot() > 0 {
                aux.activate_objective(active_level.slot())?;
            }
            let mut req = session::LpRequest::from_policy(&env.mip_policy.lp_bridge)
                .with_reduced_costs(policy::Switch::On);
            let cap = clock::QuantizedCap::from_sub_ticks(aux_cap);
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
                lp_session: None,
            })
        }
        search::RootTaskRole::DiveWorker => {
            let t_heur = clk.spent_sub_ticks();
            let stage_cap = env
                .worker_stage_budget_sub_ticks
                .min(dive_worker_cap_sub_ticks(env.round_index))
                .max(1);
            let mut frame = clk.push_bounded_frame_sub_ticks(stage_cap, env.stop_cap());
            let mut suite_driver =
                suite::HeurSuite::new(env.mip_policy.heur, env.mip_policy.lp_bridge);
            suite_driver.set_shared_model(Some(Arc::clone(&env.ctx.problems.kernel_model)));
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
                stage_budget_sub_ticks: Some(stage_cap),
                cancel,
                selected_rules: Some(explicit_rules),
                active_slot: env.ctx.objective.active_slot,
            };
            let candidates = suite_driver.run_stage(stage_req, frame.clock_mut())?;
            let _ = frame.finish();
            let spent = clk.spent_sub_ticks().saturating_sub(t_heur);
            let sw = suite_driver.last_stage_work();
            let sub_mip_ticks = sw.sub_mip_sub_ticks.min(spent);
            let root_heur_ticks = spent.saturating_sub(sub_mip_ticks);
            delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, root_heur_ticks);
            if sub_mip_ticks > 0 {
                delta.add_phase_sub_ticks(metrics::Phase::SubMip, sub_mip_ticks);
            }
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
                lp_session: None,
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
                        heur::ledger::RuleFamily::DepGraph,
                        heur::ledger::RuleFamily::RapidClique,
                        heur::ledger::RuleFamily::FeasibilityPump,
                        heur::ledger::RuleFamily::Dive(heur::ledger::DiveArm::Coefficient),
                    ]
                } else {
                    &[
                        heur::ledger::RuleFamily::DepGraph,
                        heur::ledger::RuleFamily::RapidClique,
                        heur::ledger::RuleFamily::FeasibilityPump,
                        heur::ledger::RuleFamily::IntervalSweep,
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

/// Maximum deterministic `DetClock` work budget (in ticks) for parallel `AuxLp` lanes.
const AUX_LP_CAP_TICKS: u64 = 256;

const fn aux_lp_budget_sub_ticks(worker_stage_budget_sub_ticks: u64) -> u64 {
    let cap = policy::DetBudget::from_ticks(AUX_LP_CAP_TICKS).sub_ticks();
    if worker_stage_budget_sub_ticks == 0 {
        1
    } else if worker_stage_budget_sub_ticks < cap {
        worker_stage_budget_sub_ticks
    } else {
        cap
    }
}

/// Deterministic `DetClock` per-round heuristic work cap for parallel `DiveWorker` lanes
/// (128 ticks initially, decaying smoothly by 2x per round down to a 32-tick floor).
const fn dive_worker_cap_sub_ticks(round_index: u32) -> u64 {
    let shift = if round_index > 2 { 2 } else { round_index };
    let ticks = 128_u64 >> shift;

    policy::DetBudget::from_ticks(ticks).sub_ticks()
}

#[cfg(test)]
mod tests {
    use crate::policy;

    #[test]
    fn dive_worker_cap_is_bounded_by_128_ticks_per_round_and_decays() {
        let max_round0 = policy::DetBudget::from_ticks(128).sub_ticks();
        assert_eq!(super::dive_worker_cap_sub_ticks(0), max_round0);
        assert_eq!(
            super::dive_worker_cap_sub_ticks(1),
            policy::DetBudget::from_ticks(64).sub_ticks()
        );
        assert_eq!(
            super::dive_worker_cap_sub_ticks(2),
            policy::DetBudget::from_ticks(32).sub_ticks()
        );
        assert_eq!(
            super::dive_worker_cap_sub_ticks(5),
            policy::DetBudget::from_ticks(32).sub_ticks()
        );
    }

    #[test]
    fn aux_lp_budget_is_capped_at_256_ticks() {
        let cap_256 = policy::DetBudget::from_ticks(256).sub_ticks();
        let cap_512 = policy::DetBudget::from_ticks(512).sub_ticks();
        let cap_64 = policy::DetBudget::from_ticks(64).sub_ticks();
        assert_eq!(super::aux_lp_budget_sub_ticks(cap_512), cap_256);
        assert_eq!(super::aux_lp_budget_sub_ticks(cap_64), cap_64);
    }
}
