//! Pre-LP implied/probing pass and deterministic parallel/ring primal race (`BeforeLpGate`).

use std::sync::Arc;

use milp_core::{clock, domain, exec, problem};
use milp_exact::number;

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
    pub(crate) exact_held: &'a [number::Rational],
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
        let nnz_u64 = u64::try_from(km.total_nnz().max(1)).unwrap_or(u64::MAX);
        let nnz_base = clock::DetClock::work_units_to_sub_ticks(nnz_u64.saturating_mul(2));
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

        let pre_lp_metrics = metrics::Metrics::new();
        let nnz_u64 = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);
        let lock_budget = clock::DetClock::work_units_to_sub_ticks(
            nnz_u64.saturating_mul(2).clamp(4_096, 131_072),
        )
        .min((rem_heur_budget / 2).max(1))
        .max(1);
        let lock_stage_cap = lock_budget;
        let lock_comp_headroom = if crate::heur::verify::has_continuous_columns(km) {
            suite::sibling_completion_cap_sub(
                km,
                heur::ExecutionStage::PreLp,
                &pre_lp_metrics,
                &mip_policy.lp_bridge,
            )
            .min(clock::DetClock::work_units_to_sub_ticks(65_536))
        } else {
            0
        };
        let lock_unclipped = lock_stage_cap.saturating_add(lock_comp_headroom).max(1);
        let lock_frame_cap = rem_global_after_prop
            .map_or(lock_unclipped, |rem| lock_unclipped.min(rem))
            .max(1);
        let lock_out = run_pre_lp_rule_slice(PreLpSliceRequest {
            worker: clock::WorkerId::MAIN,
            km,
            structure,
            active_slot: req.ctx.objective.active_slot,
            mip_policy,
            stage_budget_sub_ticks: lock_stage_cap,
            frame_cap_sub_ticks: lock_frame_cap,
            slice: Some(&[heur::ledger::RuleFamily::LockFixing]),
            pre_lp_seed: None,
            cancel,
        })?;
        let pre_lp_seed = lock_out.pre_lp_seed;
        global_clock.merge_deltas([lock_out.clock_delta]);
        let lock_sub_mip_ticks = lock_out.sub_mip_sub_ticks.min(lock_out.spent_sub_ticks);
        let lock_heur_ticks = lock_out.spent_sub_ticks.saturating_sub(lock_sub_mip_ticks);
        delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, lock_heur_ticks);
        if lock_sub_mip_ticks > 0 {
            delta.add_phase_sub_ticks(metrics::Phase::SubMip, lock_sub_mip_ticks);
        }
        delta.heur_lp_sub_ticks = delta
            .heur_lp_sub_ticks
            .saturating_add(lock_out.heur_lp_sub_ticks);
        ledger.merge_barrier_delta(&lock_out.ledger);

        let mut ring: Vec<heur::PrimalCandidate> = Vec::with_capacity(ring_capacity);
        for cand in lock_out.candidates {
            insert_into_ring(&mut ring, cand, ring_capacity);
        }
        if !ring.is_empty() {
            let mut eval_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
            let mut lock_ring = Vec::new();
            std::mem::swap(&mut lock_ring, &mut ring);
            let best_candidate = lock_ring.into_iter().find_map(|cand| {
                node_tasks::incumbent_from_heur_candidate(
                    node_tasks::HeurEvalInput {
                        ctx: req.ctx,
                        mip_policy,
                        incumbent_bound: None,
                        held_limits: req.exact_held,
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
            if best_candidate.is_some() {
                return Ok(BeforeLpOutcome {
                    best_candidate,
                    suite_ledger: ledger,
                    delta,
                    implied_fixings,
                    proved_infeasible: false,
                });
            }
        }

        let rem_heur_after_lock = rem_heur_budget.saturating_sub(lock_out.spent_sub_ticks);
        let rem_global_after_lock =
            rem_global_after_prop.map(|rem| rem.saturating_sub(lock_out.spent_sub_ticks));
        if rem_heur_after_lock == 0
            || rem_global_after_lock == Some(0)
            || clock::CancelToken::any_cancelled(cancel)
        {
            return Ok(BeforeLpOutcome {
                best_candidate: None,
                suite_ledger: ledger,
                delta,
                implied_fixings,
                proved_infeasible: false,
            });
        }

        let shared_worker_budget =
            (rem_heur_after_lock / u64::try_from(race_workers).unwrap_or(1)).max(1);
        let comp_headroom = if crate::heur::verify::has_continuous_columns(km) {
            suite::sibling_completion_cap_sub(
                km,
                heur::ExecutionStage::PreLp,
                &pre_lp_metrics,
                &mip_policy.lp_bridge,
            )
            .min(clock::DetClock::work_units_to_sub_ticks(65_536))
        } else {
            0
        };

        if race_workers == 1 {
            let worker_search_budget = rem_heur_after_lock.max(1);
            let worker_unclipped = worker_search_budget.saturating_add(comp_headroom);
            let worker_frame_cap =
                rem_global_after_lock.map_or(worker_unclipped, |rem| worker_unclipped.min(rem));
            let worker_out = run_pre_lp_worker(
                PreLpSliceRequest {
                    worker: clock::WorkerId::MAIN,
                    km,
                    structure,
                    active_slot: req.ctx.objective.active_slot,
                    mip_policy,
                    stage_budget_sub_ticks: worker_search_budget,
                    frame_cap_sub_ticks: worker_frame_cap,
                    slice: None,
                    pre_lp_seed: pre_lp_seed.as_deref(),
                    cancel,
                },
                race_workers,
            )?;
            global_clock.merge_deltas([worker_out.clock_delta]);
            let sub_mip_ticks = worker_out.sub_mip_sub_ticks.min(worker_out.spent_sub_ticks);
            let heur_ticks = worker_out.spent_sub_ticks.saturating_sub(sub_mip_ticks);
            delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, heur_ticks);
            if sub_mip_ticks > 0 {
                delta.add_phase_sub_ticks(metrics::Phase::SubMip, sub_mip_ticks);
            }
            delta.heur_lp_sub_ticks = delta
                .heur_lp_sub_ticks
                .saturating_add(worker_out.heur_lp_sub_ticks);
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
            let active_slot = req.ctx.objective.active_slot;
            let policy_copy = *mip_policy;
            let cancel_owned = cancel.cloned();
            let seed_arc = pre_lp_seed.map(Arc::<[i64]>::from);

            let raw_res = race_exec.execute_epoch(solve_id, cancel, move |wid| {
                let (_, horizon) = pre_lp_worker_slice_for(wid, race_workers);
                let worker_search_budget = match horizon {
                    PreLpWorkerHorizon::FullStage => rem_heur_after_lock.max(1),
                    PreLpWorkerHorizon::SharedSlice => shared_worker_budget,
                };
                let worker_unclipped = worker_search_budget.saturating_add(comp_headroom);
                let worker_frame_cap = rem_global_after_lock
                    .map_or(worker_unclipped, |rem| worker_unclipped.min(rem))
                    .max(1);
                run_pre_lp_worker(
                    PreLpSliceRequest {
                        worker: wid,
                        km: &km_arc,
                        structure: &struct_arc,
                        active_slot,
                        mip_policy: &policy_copy,
                        stage_budget_sub_ticks: worker_search_budget,
                        frame_cap_sub_ticks: worker_frame_cap,
                        slice: None,
                        pre_lp_seed: seed_arc.as_deref(),
                        cancel: cancel_owned.as_ref(),
                    },
                    race_workers,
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
                let sub_mip_ticks = w.sub_mip_sub_ticks.min(w.spent_sub_ticks);
                let heur_ticks = w.spent_sub_ticks.saturating_sub(sub_mip_ticks);
                delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, heur_ticks);
                if sub_mip_ticks > 0 {
                    delta.add_phase_sub_ticks(metrics::Phase::SubMip, sub_mip_ticks);
                }
                delta.heur_lp_sub_ticks =
                    delta.heur_lp_sub_ticks.saturating_add(w.heur_lp_sub_ticks);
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
                    held_limits: req.exact_held,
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
    sub_mip_sub_ticks: u64,
    heur_lp_sub_ticks: u64,
    clock_delta: clock::ClockDelta,
    pre_lp_seed: Option<Vec<i64>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreLpWorkerHorizon {
    FullStage,
    SharedSlice,
}

fn pre_lp_worker_slice_for(
    worker: clock::WorkerId,
    race_workers: usize,
) -> (&'static [heur::ledger::RuleFamily], PreLpWorkerHorizon) {
    const MAIN_SLICE: &[heur::ledger::RuleFamily] = &[
        heur::ledger::RuleFamily::FeasibilityJump,
        heur::ledger::RuleFamily::RapidClique,
        heur::ledger::RuleFamily::DepGraph,
        heur::ledger::RuleFamily::SetCover,
        heur::ledger::RuleFamily::Shift,
    ];
    const JUMP_ONLY: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::FeasibilityJump];

    if race_workers <= 1 {
        return (MAIN_SLICE, PreLpWorkerHorizon::FullStage);
    }

    let idx = worker.index();
    let jump_idx = race_workers.saturating_sub(1).min(3);
    if idx == jump_idx {
        return (JUMP_ONLY, PreLpWorkerHorizon::FullStage);
    }

    let slice: &'static [heur::ledger::RuleFamily] = match race_workers {
        2 => &[
            heur::ledger::RuleFamily::RapidClique,
            heur::ledger::RuleFamily::DepGraph,
            heur::ledger::RuleFamily::SetCover,
            heur::ledger::RuleFamily::Shift,
            heur::ledger::RuleFamily::IntervalSweep,
        ],
        3 => match idx {
            0 => &[
                heur::ledger::RuleFamily::SetCover,
                heur::ledger::RuleFamily::IntervalSweep,
            ],
            _ => &[
                heur::ledger::RuleFamily::RapidClique,
                heur::ledger::RuleFamily::DepGraph,
                heur::ledger::RuleFamily::Shift,
            ],
        },
        _ => match idx % 3 {
            0 => &[
                heur::ledger::RuleFamily::SetCover,
                heur::ledger::RuleFamily::IntervalSweep,
            ],
            1 => &[heur::ledger::RuleFamily::RapidClique],
            _ => &[
                heur::ledger::RuleFamily::DepGraph,
                heur::ledger::RuleFamily::Shift,
                heur::ledger::RuleFamily::IntervalSweep,
            ],
        },
    };

    (slice, PreLpWorkerHorizon::SharedSlice)
}

fn run_pre_lp_worker(
    req: PreLpSliceRequest<'_>,
    race_workers: usize,
) -> Result<WorkerRaceOutput, search::SearchError> {
    let (slice, _) = pre_lp_worker_slice_for(req.worker, race_workers);

    run_pre_lp_rule_slice(PreLpSliceRequest {
        slice: Some(slice),
        ..req
    })
}

struct PreLpSliceRequest<'a> {
    worker: clock::WorkerId,
    km: &'a Arc<crate::kernel::model::Model>,
    structure: &'a Arc<structure::Structure>,
    active_slot: usize,
    mip_policy: &'a policy::MipPolicy,
    stage_budget_sub_ticks: u64,
    frame_cap_sub_ticks: u64,
    slice: Option<&'static [heur::ledger::RuleFamily]>,
    pre_lp_seed: Option<&'a [i64]>,
    cancel: Option<&'a clock::CancelToken>,
}

fn run_pre_lp_rule_slice(
    req: PreLpSliceRequest<'_>,
) -> Result<WorkerRaceOutput, search::SearchError> {
    let worker = req.worker;
    let mip_policy = req.mip_policy;
    let mut clk = clock::DetClock::new(worker, mip_policy.execution.family_weights());
    let t0 = clk.spent_sub_ticks();
    let mut suite_driver = suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge);
    suite_driver.set_shared_model(Some(Arc::clone(req.km)));
    if let Some(seed) = req.pre_lp_seed {
        suite_driver.set_pre_lp_seed(Some(seed.to_vec()));
    }
    let m_snap = metrics::Metrics::new();

    let mut frame = clk.push_frame_sub_ticks(req.frame_cap_sub_ticks);
    let stage_req = suite::SuiteStageRequest {
        stage: heur::ExecutionStage::PreLp,
        model: req.km,
        active_slot: req.active_slot,
        relaxation: None,
        structure: Some(req.structure),
        gap: heur::GapStatus::Wide,
        dual_stagnated: heur::DualStagnationState::Nominal,
        tree_nodes_explored: 0,
        metrics: &m_snap,
        stage_budget_sub_ticks: Some(req.stage_budget_sub_ticks),
        cancel: req.cancel,
        selected_rules: req.slice,
    };
    let candidates = suite_driver.run_stage(stage_req, frame.clock_mut())?;
    let _ = frame.finish();
    let pre_lp_seed = suite_driver.take_pre_lp_seed();

    let spent = clk.spent_sub_ticks().saturating_sub(t0);
    let sw = suite_driver.last_stage_work();
    let sub_mip_sub_ticks = sw.sub_mip_sub_ticks.min(spent);
    let heur_lp_sub_ticks = sw.heur_lp_sub_ticks;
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
        sub_mip_sub_ticks,
        heur_lp_sub_ticks,
        clock_delta,
        pre_lp_seed,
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

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, exec, problem};

    use crate::kernel::model;
    use crate::policy;
    use crate::search::before_lp;

    #[test]
    fn before_lp_gate_scales_smoothly_with_nnz_and_preserves_prefix_determinism() {
        let gate_pol = policy::BeforeLpGatePolicy::default();
        let mut prev_cap = 0_u64;

        for (nrows, ncols) in [(10_usize, 40_usize), (40, 400), (200, 1_200)] {
            let mut mb = problem::builder::Builder::new();
            let tag = problem::constraint::Tag::new(0);
            let origin = problem::constraint::Origin::Model(tag);
            let mut vars = Vec::with_capacity(ncols);
            for _ in 0..ncols {
                vars.push(mb.add_binary().unwrap());
            }
            for r in 0..nrows {
                let a = (r * 3) % ncols;
                let b = (a + 1) % ncols;
                let c = (a + 2) % ncols;
                let terms = vec![
                    (vars.get(a).copied().unwrap(), 1),
                    (vars.get(b).copied().unwrap(), 1),
                    (vars.get(c).copied().unwrap(), 1),
                ];
                mb.add_linear_domain(terms, domain::Range::AtLeast(1), origin)
                    .unwrap();
            }
            mb.add_level(
                problem::objective::Sense::Minimize,
                vars.iter().map(|&v| (v, 1)),
                0_i64,
                problem::objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let km = model::Model::from_problem(&prob).unwrap();

            let dec_unlim = before_lp::BeforeLpGate::decide(&gate_pol, &km, false, 4, None);
            let dec_500k = before_lp::BeforeLpGate::decide(
                &gate_pol,
                &km,
                false,
                4,
                Some(clock::DetClock::work_units_to_sub_ticks(500_000)),
            );
            match (dec_unlim, dec_500k) {
                (
                    before_lp::GateDecision::Run {
                        stage_cap_sub_ticks: cap_a,
                        ..
                    },
                    before_lp::GateDecision::Run {
                        stage_cap_sub_ticks: cap_b,
                        ..
                    },
                ) => {
                    assert_eq!(cap_a, cap_b);
                    assert!(cap_a <= gate_pol.work_ceiling.sub_ticks());
                    assert!(
                        cap_a >= prev_cap,
                        "stage_cap must scale monotonically with nnz ({cap_a} < {prev_cap})"
                    );
                    prev_cap = cap_a;
                }
                _ => panic!("expected Run decisions"),
            }
        }
    }

    fn build_cond_card_cover_level0_problem(
        items: usize,
        groups: usize,
        k_cap: usize,
        perm_idx: u64,
    ) -> problem::Problem {
        let mut rng = clock::DeterministicRng::new(
            0x636f_6e64_6361_7264_u64 ^ (items as u64),
            0,
            0,
            clock::WorkerId::MAIN,
        );
        let mut group_order: Vec<usize> = (0..groups).collect();
        for i in (1..group_order.len()).rev() {
            let j =
                usize::try_from(rng.next_bounded(u64::try_from(i + 1).unwrap_or(1))).unwrap_or(0);
            group_order.swap(i, j);
        }
        let mut planted_slot = vec![None; groups];
        for (slot, &g) in group_order.iter().take(k_cap).enumerate() {
            if let Some(dst) = planted_slot.get_mut(g) {
                *dst = Some(slot);
            }
        }

        let miss_lo = (items * 10 / 100).max(2);
        let miss_hi = (items * 15 / 100).max(miss_lo);
        let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(groups);
        for slot_opt in planted_slot {
            let span = miss_hi.saturating_sub(miss_lo).saturating_add(1);
            let miss_count = miss_lo
                + usize::try_from(rng.next_bounded(u64::try_from(span).unwrap_or(1))).unwrap_or(0);
            let mut missed = vec![false; items];
            let mut missed_cnt = 0_usize;
            let mut candidates: Vec<usize> = match slot_opt {
                Some(slot) => {
                    if k_cap == 3 {
                        for other_slot in 0..k_cap {
                            if other_slot != slot
                                && let Some(flag) = missed.get_mut(other_slot)
                                && !*flag
                            {
                                *flag = true;
                                missed_cnt = missed_cnt.saturating_add(1);
                            }
                        }
                    }
                    (0..items)
                        .filter(|&p| p % k_cap != slot && !missed.get(p).copied().unwrap_or(false))
                        .collect()
                }
                None => (0..items).collect(),
            };
            for i in (1..candidates.len()).rev() {
                let j = usize::try_from(rng.next_bounded(u64::try_from(i + 1).unwrap_or(1)))
                    .unwrap_or(0);
                candidates.swap(i, j);
            }
            for p in candidates {
                if missed_cnt >= miss_count {
                    break;
                }
                if let Some(flag) = missed.get_mut(p)
                    && !*flag
                {
                    *flag = true;
                    missed_cnt = missed_cnt.saturating_add(1);
                }
            }
            let covered: Vec<usize> = (0..items)
                .filter(|&p| !missed.get(p).copied().unwrap_or(false))
                .collect();
            group_covers.push(covered);
        }

        let mut x_specs = Vec::new();
        for (g, cov) in group_covers.iter().enumerate() {
            for &p in cov {
                x_specs.push((g, p));
            }
        }
        let n_base = groups + 4;
        let total = n_base + x_specs.len();
        let mut col_order: Vec<usize> = (0..total).collect();
        if perm_idx > 0 {
            let mut p_rng = clock::DeterministicRng::new(
                0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(perm_idx) ^ (items as u64),
                0,
                0,
                clock::WorkerId::MAIN,
            );
            for i in (1..col_order.len()).rev() {
                let j = usize::try_from(p_rng.next_bounded(u64::try_from(i + 1).unwrap_or(1)))
                    .unwrap_or(0);
                col_order.swap(i, j);
            }
        }

        let mut mb = problem::builder::Builder::new();
        let mut log_to_col = vec![problem::column::Id::new(0); total];
        for &log_idx in &col_order {
            let cid = if log_idx == groups + 2 {
                mb.add_integer(0, i64::try_from(groups.saturating_sub(1)).unwrap_or(1))
                    .unwrap()
            } else if log_idx == groups + 3 {
                mb.add_integer(0, i64::try_from(items.saturating_mul(24)).unwrap_or(100))
                    .unwrap()
            } else {
                mb.add_binary().unwrap()
            };
            if let Some(slot) = log_to_col.get_mut(log_idx) {
                *slot = cid;
            }
        }

        let u_cols: Vec<_> = (0..groups)
            .filter_map(|g| log_to_col.get(g).copied())
            .collect();
        let v_col = log_to_col.get(groups).copied().unwrap();
        let v_off_col = log_to_col.get(groups + 1).copied().unwrap();
        let excess_col = log_to_col.get(groups + 2).copied().unwrap();
        let t_max_col = log_to_col.get(groups + 3).copied().unwrap();
        let tag = problem::constraint::Tag::new(0);
        let origin = problem::constraint::Origin::Model(tag);

        let mut rows: Vec<(Vec<(problem::column::Id, i64)>, domain::Range)> = Vec::new();
        rows.push((vec![(v_col, 1), (v_off_col, 1)], domain::Range::Equal(1)));
        let mut excess_terms: Vec<_> = u_cols.iter().map(|&u| (u, 1)).collect();
        excess_terms.push((excess_col, -1));
        rows.push((excess_terms, domain::Range::AtMost(1)));
        rows.push((
            u_cols.iter().map(|&u| (u, 1)).collect(),
            domain::Range::AtMost(i64::try_from(k_cap).unwrap_or(2)),
        ));

        let mut item_rows: Vec<Vec<(problem::column::Id, i64)>> = vec![Vec::new(); items];
        let mut epi_rows: Vec<Vec<(problem::column::Id, i64)>> =
            vec![vec![(t_max_col, -1)]; groups];
        for (x_idx, &(g, p)) in x_specs.iter().enumerate() {
            let x_col = log_to_col.get(n_base + x_idx).copied().unwrap();
            let u_g = u_cols.get(g).copied().unwrap();
            rows.push((vec![(x_col, 1), (u_g, -1)], domain::Range::AtMost(0)));
            if let Some(ir) = item_rows.get_mut(p) {
                ir.push((x_col, 1));
            }
            if let Some(er) = epi_rows.get_mut(g) {
                let dur = i64::try_from(((g * 7 + p * 11) % 21) + 4).unwrap_or(5);
                er.push((x_col, dur));
            }
        }
        for er in epi_rows {
            rows.push((er, domain::Range::AtMost(0)));
        }
        for ir in item_rows {
            rows.push((ir, domain::Range::Equal(1)));
        }

        if perm_idx > 0 {
            let mut r_rng = clock::DeterministicRng::new(
                0x517c_c1b7_2722_0a95_u64.wrapping_mul(perm_idx) ^ (groups as u64),
                0,
                0,
                clock::WorkerId::MAIN,
            );
            for i in (1..rows.len()).rev() {
                let j = usize::try_from(r_rng.next_bounded(u64::try_from(i + 1).unwrap_or(1)))
                    .unwrap_or(0);
                rows.swap(i, j);
            }
        }

        for (terms, range) in rows {
            mb.add_linear_domain(terms, range, origin).unwrap();
        }
        mb.add_indicator(
            v_off_col,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(excess_col, 1)],
            problem::scalar::LinearRange::le(0),
            origin,
        )
        .unwrap();
        mb.add_level(
            problem::objective::Sense::Minimize,
            vec![(v_col, 1)],
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .unwrap();
        mb.build().unwrap()
    }

    #[test]
    fn before_lp_gate_finds_cond_card_cover_feasibility_across_permutations() {
        let mip_policy = policy::MipPolicy::default();
        for &(items, groups, k_cap) in &[(60_usize, 25_usize, 2_usize), (100, 30, 3)] {
            for perm_idx in [0_u64, 1, 2] {
                let prob = build_cond_card_cover_level0_problem(items, groups, k_cap, perm_idx);
                let mut pre_clk = clock::DetClock::new(
                    clock::WorkerId::MAIN,
                    mip_policy.execution.family_weights(),
                );
                let mut g_clk = clock::GlobalClock::new(mip_policy.execution.family_weights());
                let (pre_out, _) = crate::search::restart::run_bounded_presolve(
                    &prob,
                    mip_policy.presolve,
                    milp_core::space::Acceptance::Every,
                    &mip_policy,
                    (&mut g_clk, &mut pre_clk),
                    None,
                )
                .expect("presolve ok");
                let prob_arc = std::sync::Arc::new(prob);
                let ctx = match pre_out {
                    crate::presolve::record::Outcome::Reduced(red) => std::sync::Arc::new(
                        crate::search::restart::build_level_ctx(
                            std::sync::Arc::new(red.problem),
                            prob_arc,
                            red.postsolve,
                            red.structure,
                            0,
                        )
                        .expect("ctx"),
                    ),
                    crate::presolve::record::Outcome::Unchanged {
                        postsolve,
                        structure,
                        ..
                    } => std::sync::Arc::new(
                        crate::search::restart::build_level_ctx(
                            std::sync::Arc::clone(&prob_arc),
                            prob_arc,
                            *postsolve,
                            *structure,
                            0,
                        )
                        .expect("ctx"),
                    ),
                    other => panic!("unexpected presolve outcome: {other:?}"),
                };

                let gate_decision = before_lp::BeforeLpGate::decide(
                    &mip_policy.search.before_lp_gate,
                    &ctx.problems.kernel_model,
                    false,
                    1,
                    None,
                );
                let gate_out = before_lp::BeforeLpGate::execute(
                    before_lp::BeforeLpExecRequest {
                        ctx: &ctx,
                        mip_policy: &mip_policy,
                        execution: &exec::Execution::Inline,
                        decision: gate_decision,
                        exact_held: &[],
                        cancel: None,
                    },
                    &mut g_clk,
                )
                .expect("gate ok");
                assert!(
                    gate_out.best_candidate.is_some(),
                    "BeforeLpGate (Inline) missed feasibility on ({items}x{groups}, K={k_cap}, perm={perm_idx})"
                );

                let pool_cfg =
                    exec::ThreadPoolConfig::new(exec::WorkerCount::new(4).expect("4 workers"));
                let pool = exec::ThreadPool::new(pool_cfg).expect("pool");
                let pool_exec = exec::Execution::Pool {
                    pool,
                    workers: exec::WorkerCount::new(4).expect("4 workers"),
                };
                let mut g_clk_pool = clock::GlobalClock::new(mip_policy.execution.family_weights());
                let gate_dec_pool = before_lp::BeforeLpGate::decide(
                    &mip_policy.search.before_lp_gate,
                    &ctx.problems.kernel_model,
                    false,
                    4,
                    None,
                );
                let gate_out_pool = before_lp::BeforeLpGate::execute(
                    before_lp::BeforeLpExecRequest {
                        ctx: &ctx,
                        mip_policy: &mip_policy,
                        execution: &pool_exec,
                        decision: gate_dec_pool,
                        exact_held: &[],
                        cancel: None,
                    },
                    &mut g_clk_pool,
                )
                .expect("pool gate ok");
                assert!(
                    gate_out_pool.best_candidate.is_some(),
                    "BeforeLpGate (Pool 4w) missed feasibility on ({items}x{groups}, K={k_cap}, perm={perm_idx})"
                );
            }
        }
    }

    #[test]
    fn main_pre_lp_worker_orders_feasibility_jump_before_rapid_clique() {
        let (main_slice, horizon) = super::pre_lp_worker_slice_for(clock::WorkerId::MAIN, 1);
        assert_eq!(horizon, super::PreLpWorkerHorizon::FullStage);
        let jump_pos = main_slice
            .iter()
            .position(|rule| *rule == crate::heur::ledger::RuleFamily::FeasibilityJump)
            .expect("FeasibilityJump must be in MAIN pre-LP slice");
        let clique_pos = main_slice
            .iter()
            .position(|rule| *rule == crate::heur::ledger::RuleFamily::RapidClique)
            .expect("RapidClique must be in MAIN pre-LP slice");
        assert!(jump_pos < clique_pos);
    }

    #[test]
    fn parallel_pre_lp_worker_preserves_full_stage_horizon_for_feasibility_jump() {
        for workers in [1_usize, 2, 3, 4] {
            let has_full_jump = (0..workers).any(|idx| {
                let (slice, horizon) = super::pre_lp_worker_slice_for(
                    clock::WorkerId::new(u16::try_from(idx).unwrap_or(0)),
                    workers,
                );
                horizon == super::PreLpWorkerHorizon::FullStage
                    && slice.contains(&crate::heur::ledger::RuleFamily::FeasibilityJump)
            });
            assert!(
                has_full_jump,
                "workers={workers} must retain a FullStage FeasibilityJump worker"
            );
        }
    }
}
