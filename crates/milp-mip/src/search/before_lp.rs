//! Pre-LP implied/probing pass and deterministic parallel/ring primal race (`BeforeLpGate`).

use std::sync::Arc;

use milp_core::{clock, domain, exec, problem};

use crate::branch::state;
use crate::heur::{self, suite};
use crate::kernel::{metrics, propagation, structure, trail};
use crate::policy;
use crate::search;
use crate::search::node_tasks;

const MAX_GATE_RING_FLOOR: usize = 1;

/// Decision returned by [`BeforeLpGate::decide`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GateDecision {
    /// Skip pre-LP primal passes (disabled or carried incumbent present).
    Skip,
    /// Execute pre-LP probing and bounded primal race up to `stage_cap_sub_ticks`, hard-stopped by `global_cap_sub_ticks`.
    Run {
        stage_cap_sub_ticks: u64,
        global_cap_sub_ticks: Option<u64>,
        race_workers: usize,
        ring_capacity: usize,
    },
}

/// Output accumulated from [`BeforeLpGate::execute`].
pub(crate) struct BeforeLpOutcome {
    pub(crate) best_candidate: Option<search::IncumbentRecord>,
    pub(crate) suite_ledger: heur::HeuristicLedger,
    pub(crate) delta: metrics::MetricsDelta,
    pub(crate) implied_fixings: Vec<(problem::column::Id, bool, i64)>,
    pub(crate) proved_infeasible: bool,
}

/// Bundled inputs executing [`BeforeLpGate::execute`] cleanly.
pub(crate) struct BeforeLpExecRequest<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) execution: &'a exec::Execution,
    pub(crate) decision: GateDecision,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Deterministic controller deciding pre-LP gating, budget scaling, and bounded worker racing.
pub(crate) struct BeforeLpGate;

impl BeforeLpGate {
    /// Evaluates whether the pre-LP gate runs and computes smooth frame budgets without dimension cliffs.
    pub(crate) fn decide(
        gate_policy: &policy::BeforeLpGatePolicy,
        km: &crate::kernel::model::Model,
        has_incumbent: bool,
        available_workers: usize,
        remaining_global_cap: Option<u64>,
    ) -> GateDecision {
        if gate_policy.enabled.is_off() {
            return GateDecision::Skip;
        }
        if gate_policy.skip_when_incumbent_present.is_on() && has_incumbent {
            return GateDecision::Skip;
        }

        let total_cols = km.num_cols().max(1);
        let unfixed_int_cols = km
            .columns()
            .iter()
            .filter(|col| {
                col.integrality == problem::column::Integrality::Integer && col.lower != col.upper
            })
            .count();

        let density_pm =
            u64::try_from(unfixed_int_cols.saturating_mul(1_000) / total_cols).unwrap_or(1_000);
        let target_pm = u64::from(gate_policy.heavy_int_density_per_mille.get().max(1));

        let scale_min_pm = u64::from(gate_policy.scale_min.get());
        let scale_max_pm = u64::from(gate_policy.scale_max.get()).max(scale_min_pm);
        let weighted_pm = scale_min_pm.saturating_add(
            scale_max_pm
                .saturating_sub(scale_min_pm)
                .saturating_mul(density_pm.min(target_pm))
                / target_pm,
        );
        let nnz_base = u64::try_from(km.total_nnz().max(1))
            .unwrap_or(u64::MAX)
            .saturating_mul(1_024);
        let scaled = nnz_base.saturating_mul(weighted_pm) / 1_000;
        let stage_cap = scaled.min(gate_policy.work_ceiling.sub_ticks()).max(1);
        if let Some(0) = remaining_global_cap {
            return GateDecision::Skip;
        }

        let race_workers = available_workers
            .min(usize::from(gate_policy.max_race_workers.get()))
            .max(1);
        let ring_capacity = usize::try_from(gate_policy.ring_capacity.get())
            .unwrap_or(MAX_GATE_RING_FLOOR)
            .max(MAX_GATE_RING_FLOOR);

        GateDecision::Run {
            stage_cap_sub_ticks: stage_cap,
            global_cap_sub_ticks: remaining_global_cap,
            race_workers,
            ring_capacity,
        }
    }

    /// Executes pre-LP propagation and bounded ring race cleanly under `DetClock` frames.
    pub(crate) fn execute(
        req: BeforeLpExecRequest<'_>,
        global_clock: &mut clock::GlobalClock,
    ) -> Result<BeforeLpOutcome, search::SearchError> {
        let mut ledger = heur::HeuristicLedger::new();
        let mut delta = metrics::MetricsDelta::new();
        let mip_policy = req.mip_policy;
        let active_level = req.ctx.objective.active_level;
        let km = &req.ctx.problems.kernel_model;
        let structure = &req.ctx.problems.structure;
        let cancel = req.cancel;
        let GateDecision::Run {
            stage_cap_sub_ticks,
            global_cap_sub_ticks,
            race_workers,
            ring_capacity,
        } = req.decision
        else {
            return Ok(BeforeLpOutcome {
                best_candidate: None,
                suite_ledger: ledger,
                delta,
                implied_fixings: Vec::new(),
                proved_infeasible: false,
            });
        };

        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(BeforeLpOutcome {
                best_candidate: None,
                suite_ledger: ledger,
                delta,
                implied_fixings: Vec::new(),
                proved_infeasible: false,
            });
        }

        let mut main_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut root_trail = trail::Trail::from_model(km);
        let mut prop = propagation::Propagation::new(Arc::clone(km));

        let prop_cap = (stage_cap_sub_ticks / 4).max(1);
        let prop_frame_cap = global_cap_sub_ticks.map_or(prop_cap, |rem| prop_cap.min(rem.max(1)));
        let prop_res = {
            let t0 = main_clk.spent_sub_ticks();
            let mut frame = main_clk.push_frame_sub_ticks(prop_frame_cap);
            let out = prop.propagate(
                &mut root_trail,
                structure,
                active_level,
                None,
                frame.clock_mut(),
            );
            let _ = frame.finish();
            delta.record_phase_elapsed(metrics::Phase::PropagationConflict, t0, &main_clk);
            out
        };

        if matches!(prop_res, propagation::PropagateOutcome::Conflict { .. }) {
            let clk_delta = main_clk.take_delta();
            global_clock.merge_deltas([clk_delta]);
            return Ok(BeforeLpOutcome {
                best_candidate: None,
                suite_ledger: ledger,
                delta,
                implied_fixings: Vec::new(),
                proved_infeasible: true,
            });
        }

        let mut implied_fixings = Vec::new();
        for entry in root_trail.entries() {
            if let Some(col_spec) = km.columns().get(entry.column.slot())
                && col_spec.integrality == problem::column::Integrality::Integer
            {
                let is_lower = matches!(entry.side, domain::Side::Lower);
                implied_fixings.push((entry.column, is_lower, entry.applied));
            }
        }

        let pre_clk_spent = main_clk.spent_sub_ticks();
        let rem_heur_budget =
            stage_cap_sub_ticks.saturating_sub(pre_clk_spent.min(stage_cap_sub_ticks));
        let rem_global_after_prop =
            global_cap_sub_ticks.map(|rem| rem.saturating_sub(pre_clk_spent));
        let main_delta = main_clk.take_delta();
        global_clock.merge_deltas([main_delta]);

        let pre_lp_enabled =
            mip_policy.heur.enabled.is_on() && mip_policy.heur.pre_lp_enabled.is_on();
        if rem_heur_budget == 0 || !pre_lp_enabled || rem_global_after_prop == Some(0) {
            return Ok(BeforeLpOutcome {
                best_candidate: None,
                suite_ledger: ledger,
                delta,
                implied_fixings,
                proved_infeasible: false,
            });
        }

        let per_worker_budget = (rem_heur_budget / u64::try_from(race_workers).unwrap_or(1)).max(1);
        let worker_frame_cap =
            rem_global_after_prop.map_or(per_worker_budget, |rem| per_worker_budget.min(rem));
        let mut ring: Vec<heur::PrimalCandidate> = Vec::with_capacity(ring_capacity);

        if race_workers == 1 {
            let worker_out = run_pre_lp_worker(
                clock::WorkerId::MAIN,
                km,
                structure,
                mip_policy,
                per_worker_budget,
                worker_frame_cap,
                cancel,
            )?;
            global_clock.merge_deltas([worker_out.clock_delta]);
            delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, worker_out.spent_sub_ticks);
            ledger.merge_barrier_delta(&worker_out.ledger);
            for cand in worker_out.candidates {
                insert_into_ring(&mut ring, cand, ring_capacity);
            }
        } else {
            let wcount = exec::WorkerCount::new(u16::try_from(race_workers).unwrap_or(1))
                .map_err(|source| search::SearchError::Exec { source })?;
            let race_exec = match req.execution {
                exec::Execution::Pool { pool, .. } => exec::Execution::Pool {
                    pool: pool.clone(),
                    workers: wcount,
                },
                _ => {
                    let cfg = exec::ThreadPoolConfig::new(wcount);
                    let pool = exec::ThreadPool::new(cfg)
                        .map_err(|source| search::SearchError::Exec { source })?;
                    exec::Execution::Pool {
                        pool,
                        workers: wcount,
                    }
                }
            };
            let solve_id = exec::SolveId::new(1);
            let km_arc = Arc::clone(km);
            let struct_arc = Arc::clone(structure);
            let policy_copy = *mip_policy;
            let cancel_owned = cancel.cloned();

            let raw_res = race_exec.execute_epoch(solve_id, cancel, move |wid| {
                run_pre_lp_worker(
                    wid,
                    &km_arc,
                    &struct_arc,
                    &policy_copy,
                    per_worker_budget,
                    worker_frame_cap,
                    cancel_owned.as_ref(),
                )
            });

            let worker_results: Vec<WorkerRaceOutput> = match raw_res {
                Ok(list) => list.into_iter().collect::<Result<Vec<_>, _>>()?,
                Err(exec::ExecError::Cancelled { .. }) => Vec::new(),
                Err(source) => return Err(search::SearchError::Exec { source }),
            };

            let mut sorted = worker_results;
            sorted.sort_by_key(|w| w.worker);
            let mut clk_deltas = Vec::with_capacity(sorted.len());
            for w in sorted {
                clk_deltas.push(w.clock_delta);
                delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, w.spent_sub_ticks);
                ledger.merge_barrier_delta(&w.ledger);
                for cand in w.candidates {
                    insert_into_ring(&mut ring, cand, ring_capacity);
                }
            }
            global_clock.merge_deltas(clk_deltas);
        }

        let mut eval_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let best_candidate = ring.into_iter().find_map(|cand| {
            node_tasks::incumbent_from_heur_candidate(
                node_tasks::HeurEvalInput {
                    ctx: req.ctx,
                    mip_policy,
                    incumbent_bound: None,
                    held_limits: &[],
                    found_at_node: 0,
                    found_work_sub_ticks: global_clock.level_sub_ticks(),
                    cancel,
                },
                cand,
                &mut eval_clk,
            )
        });
        let eval_delta = eval_clk.take_delta();
        global_clock.merge_deltas([eval_delta]);

        Ok(BeforeLpOutcome {
            best_candidate,
            suite_ledger: ledger,
            delta,
            implied_fixings,
            proved_infeasible: false,
        })
    }
}

struct WorkerRaceOutput {
    worker: clock::WorkerId,
    candidates: Vec<heur::PrimalCandidate>,
    ledger: heur::HeuristicLedger,
    spent_sub_ticks: u64,
    clock_delta: clock::ClockDelta,
}

fn run_pre_lp_worker(
    worker: clock::WorkerId,
    km: &Arc<crate::kernel::model::Model>,
    structure: &Arc<structure::Structure>,
    mip_policy: &policy::MipPolicy,
    stage_budget_sub_ticks: u64,
    frame_cap_sub_ticks: u64,
    cancel: Option<&clock::CancelToken>,
) -> Result<WorkerRaceOutput, search::SearchError> {
    let mut clk = clock::DetClock::new(worker, mip_policy.execution.family_weights());
    let t0 = clk.spent_sub_ticks();
    let mut suite_driver = suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge);
    let m_snap = metrics::Metrics::new();

    let slice: Option<&'static [heur::ledger::RuleFamily]> = if worker == clock::WorkerId::MAIN {
        Some(&[
            heur::ledger::RuleFamily::LockFixing,
            heur::ledger::RuleFamily::RapidClique,
            heur::ledger::RuleFamily::FeasibilityJump,
            heur::ledger::RuleFamily::SetCover,
            heur::ledger::RuleFamily::Shift,
        ])
    } else {
        let rules: &'static [heur::ledger::RuleFamily] = match worker.index() % 4 {
            0 => &[
                heur::ledger::RuleFamily::LockFixing,
                heur::ledger::RuleFamily::SetCover,
            ],
            1 => &[
                heur::ledger::RuleFamily::DepGraph,
                heur::ledger::RuleFamily::RapidClique,
            ],
            2 => &[
                heur::ledger::RuleFamily::Shift,
                heur::ledger::RuleFamily::IntervalSweep,
            ],
            _ => &[heur::ledger::RuleFamily::FeasibilityJump],
        };
        Some(rules)
    };

    let mut frame = clk.push_frame_sub_ticks(frame_cap_sub_ticks);
    let stage_req = suite::SuiteStageRequest {
        stage: heur::ExecutionStage::PreLp,
        model: km,
        relaxation: None,
        structure: Some(structure),
        gap: heur::GapStatus::Wide,
        dual_stagnated: heur::DualStagnationState::Nominal,
        tree_nodes_explored: 0,
        metrics: &m_snap,
        stage_budget_sub_ticks: Some(stage_budget_sub_ticks),
        cancel,
        selected_rules: slice,
    };
    let candidates = suite_driver.run_stage(stage_req, frame.clock_mut())?;
    let _ = frame.finish();

    let spent = clk.spent_sub_ticks().saturating_sub(t0);
    let clock_delta = clk.take_delta();
    let outcome = if candidates.is_empty() {
        heur::SlotOutcome::NoSolution
    } else {
        heur::SlotOutcome::FoundSolution
    };
    let mut ledger = suite_driver.ledger;
    ledger.record(heur::LedgerDelta::new(
        policy::HeuristicSlot::GLOBAL,
        spent,
        outcome,
        0,
    ));

    Ok(WorkerRaceOutput {
        worker,
        candidates,
        ledger,
        spent_sub_ticks: spent,
        clock_delta,
    })
}

fn insert_into_ring(
    ring: &mut Vec<heur::PrimalCandidate>,
    cand: heur::PrimalCandidate,
    cap: usize,
) {
    ring.push(cand);
    ring.sort_by(|a, b| {
        a.objective
            .cmp(&b.objective)
            .then_with(|| a.slot.cmp(&b.slot))
    });
    if ring.len() > cap {
        ring.truncate(cap);
    }
}
