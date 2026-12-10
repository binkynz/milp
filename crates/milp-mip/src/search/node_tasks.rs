//! Per-worker node batch execution, generation-stamped cut delta sync, clause delta sync,
//! and metered tree heuristics.

use std::sync::Arc;

use milp_core::{check, clock, domain, space};
use milp_exact::number;

use crate::branch::{self, candidate, reduced_costs, state, store, worker};
#[cfg(feature = "vipr")]
use crate::cert::{self, leaf as cert_leaf, stitch};
use crate::cuts::{cut, pool, round};
use crate::heur::{self, suite};
use crate::kernel::{conflict, metrics};
use crate::lp_bridge::session;
use crate::policy;
use crate::search;
use crate::search::epoch;

/// Output produced by one worker task execution within a barrier epoch.
pub(crate) struct WorkerTaskResult {
    pub(crate) worker_id: clock::WorkerId,
    pub(crate) epoch_delta: worker::WorkerEpochDelta,
    pub(crate) spawned: Vec<store::StoredNode>,
    pub(crate) paused_task: Option<epoch::PausedNodeRecord>,
    pub(crate) candidates: Vec<search::IncumbentRecord>,
    pub(crate) separated_cuts: Vec<cut::Cut>,
    pub(crate) heur_ledger: heur::HeuristicLedger,
    pub(crate) last_primals: Option<Vec<f64>>,
    pub(crate) clock_delta: clock::ClockDelta,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_fragment: Option<stitch::WorkerProofFragment>,
}

/// Persistent worker-local synchronization cursor and solver state across epochs.
pub(crate) struct WorkerSlot {
    pub(crate) state: worker::WorkerState,
    pub(crate) heur_suite: suite::HeurSuite,
    pub(crate) worker_cuts: Vec<pool::WorkerCutRecord>,
    pub(crate) synced_cuts_rev: u64,
}

impl WorkerSlot {
    /// Initializes a worker slot from shared level context and policy.
    pub(crate) fn new(
        worker_id: clock::WorkerId,
        ctx: &state::LevelContext,
        mip_policy: &policy::MipPolicy,
        epoch_gen: u32,
    ) -> Result<Self, search::SearchError> {
        let seed = 0x9e37_79b9_7f4a_7c15_u64 ^ u64::from(worker_id.get());
        let state =
            worker::WorkerState::from_context(ctx, *mip_policy, worker_id, seed, epoch_gen)?;
        let heur_suite = suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge);

        Ok(Self {
            state,
            heur_suite,
            worker_cuts: Vec::new(),
            synced_cuts_rev: 0,
        })
    }
}

/// Shared immutable epoch snapshot distributed to workers (`Send + Sync`).
pub(crate) struct EpochSharedView {
    pub(crate) ctx: Arc<state::LevelContext>,
    pub(crate) mip_policy: policy::MipPolicy,
    pub(crate) shared_pool: Arc<pool::CutPool>,
    pub(crate) pool_rev: u64,
    pub(crate) shared_clauses: Arc<conflict::ConflictStore>,
    pub(crate) global_fixings: Arc<Vec<reduced_costs::GlobalFixing>>,
    pub(crate) incumbent_bound: Option<number::Rational>,
    pub(crate) incumbent_rank: Option<space::Rank>,
    pub(crate) held_limits: Arc<Vec<number::Rational>>,
    pub(crate) topology: worker::ExecutionTopology,
    pub(crate) root_primals: Option<Arc<Vec<f64>>>,
    pub(crate) nodes_explored: u64,
    pub(crate) epoch_index: u64,
    pub(crate) metrics: metrics::Metrics,
    pub(crate) level_sub_ticks_at_epoch_start: u64,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_snapshot: Option<Arc<stitch::ViprEpochSnapshot>>,
}

/// Executes a single worker's epoch assignment cleanly under `DetClock::push_frame_sub_ticks`,
/// synchronizing generation-stamped cuts, delta learned clauses, and metered tree heuristics.
pub(crate) fn execute_worker_assignment(
    slot: &mut WorkerSlot,
    assignment: &epoch::WorkerEpochAssignment,
    view: &EpochSharedView,
    cancel: Option<&clock::CancelToken>,
) -> Result<WorkerTaskResult, search::SearchError> {
    let worker_id = assignment.worker_id;
    let epoch_gen = u32::try_from(
        view.epoch_index
            .saturating_mul(1_024)
            .saturating_add(worker_id.index() as u64)
            .saturating_add(1),
    )
    .unwrap_or(u32::MAX);
    slot.state.runtime.node_allocator.reset_epoch(epoch_gen, 1);

    let mut heur_ledger = heur::HeuristicLedger::new();
    let mut spawned = Vec::new();
    let mut paused_task = None;
    let mut candidates = Vec::new();
    let mut separated_cuts = Vec::new();
    let mut last_primals = None;

    sync_worker_pool_cuts(slot, view)?;

    let active_node_id = assignment.node.as_ref().map(|n| n.id);
    #[cfg(feature = "vipr")]
    let mut vipr_frag = view
        .vipr_snapshot
        .as_ref()
        .map(|snap| snap.start_builder(worker_id, active_node_id));
    #[cfg(not(feature = "vipr"))]
    let _ = active_node_id;

    match assignment.kind {
        search::EpochTaskKind::NodeBatch | search::EpochTaskKind::StrongBranchProbe => {
            if let Some(mut node) = assignment.node.clone() {
                let mut local_clauses = (*view.shared_clauses).clone();
                let tree_cuts_switch = if assignment.apply_tree_cuts
                    && view.mip_policy.cert.mode != policy::CertifiedMode::Vipr
                {
                    policy::Switch::On
                } else {
                    policy::Switch::Off
                };
                let spec = worker::NodeRunSpec {
                    ctx: &view.ctx,
                    global_fixings: view.global_fixings.as_slice(),
                    incumbent_bound: view.incumbent_bound.as_ref(),
                    incumbent_rank: view.incumbent_rank.as_ref(),
                    held_limits: view.held_limits.as_slice(),
                    topology: view.topology,
                    tree_cuts_enabled: tree_cuts_switch,
                };
                let mut local_pool = (*view.shared_pool).clone();
                let mut tables = worker::NodeStepTables {
                    clauses: Some(&mut local_clauses),
                    cut_pool: Some(&mut local_pool),
                    cancel: cancel.map(clock::CancelToken::as_atomic),
                };

                let step_res =
                    match worker::run_node_step(&spec, &mut node, &mut slot.state, &mut tables) {
                        Ok(res) => res,
                        Err(branch::BranchError::Stopped { .. }) => {
                            paused_task = Some(epoch::PausedNodeRecord {
                                task: store::PausedTask::new(
                                    worker_id,
                                    node.id,
                                    node.bound.lower.clone(),
                                    node.tree.depth,
                                    node.tree.generation,
                                    store::PausedTaskKind::NodeLp,
                                ),
                                node,
                            });
                            let epoch_delta = slot.state.flush_epoch_output();
                            let clock_delta = slot.state.runtime.clock.take_delta();
                            return Ok(WorkerTaskResult {
                                worker_id,
                                epoch_delta,
                                spawned,
                                paused_task,
                                candidates,
                                separated_cuts,
                                heur_ledger,
                                last_primals,
                                clock_delta,
                                #[cfg(feature = "vipr")]
                                vipr_fragment: vipr_frag.map(stitch::FragmentBuilder::finish),
                            });
                        }
                        Err(err) => return Err(err.into()),
                    };
                let is_branched = matches!(step_res.kind, worker::NodeStepKind::Branched { .. });

                if !step_res.emitted_cuts.is_empty() {
                    separated_cuts.extend(step_res.emitted_cuts);
                }
                if step_res.last_primals.is_some() {
                    last_primals = step_res.last_primals;
                }

                match step_res.kind {
                    worker::NodeStepKind::IntegralAccepted {
                        incumbent,
                        children,
                    } => {
                        if let Some(rec) = incumbent_from_eval_candidate(
                            &view.ctx,
                            &incumbent.candidate,
                            heur::CandidateSource::Rounding,
                            policy::HeuristicSlot::GLOBAL,
                            view.nodes_explored,
                            view.level_sub_ticks_at_epoch_start,
                        ) {
                            candidates.push(rec);
                        }
                        spawned.extend(children);
                    }
                    worker::NodeStepKind::LazyReenqueue { child } => {
                        spawned.push(child);
                    }
                    worker::NodeStepKind::Branched { children, .. } => {
                        spawned.extend(children);
                    }
                    worker::NodeStepKind::Paused { task, updated_node } => {
                        paused_task = Some(epoch::PausedNodeRecord {
                            task,
                            node: updated_node,
                        });
                    }
                    worker::NodeStepKind::DomainCrossed
                    | worker::NodeStepKind::Narrowed
                    | worker::NodeStepKind::ClosedInfeasible
                    | worker::NodeStepKind::ClosedCutoff
                    | worker::NodeStepKind::ClosedDominated
                    | worker::NodeStepKind::IntegralRejected => {}
                }

                // Execute lightweight metered tree heuristic pass on branched nodes when enabled.
                if assignment.kind == search::EpochTaskKind::NodeBatch
                    && is_branched
                    && paused_task.is_none()
                    && view.mip_policy.heur.enabled.is_on()
                    && view.mip_policy.cert.mode != policy::CertifiedMode::Vipr
                {
                    let tree_budget = (assignment.work_cap_sub_ticks / 8).max(256);
                    let mut out = run_tree_heur_pass(
                        slot,
                        view,
                        last_primals.as_deref(),
                        node.tree.depth,
                        tree_budget,
                        cancel,
                    )?;
                    heur_ledger.merge_barrier_delta(&out.ledger);
                    candidates.append(&mut out.candidates);
                }

                #[cfg(feature = "vipr")]
                if let Some(ref mut frag) = vipr_frag
                    && paused_task.is_none()
                {
                    record_node_step_vipr(
                        frag,
                        &view.ctx,
                        &view.mip_policy,
                        &node,
                        &spawned,
                        &mut slot.state.runtime.clock,
                    )?;
                }
            }
        }
        search::EpochTaskKind::HeuristicSlot(_heur_slot) => {
            if view.mip_policy.heur.enabled.is_on()
                && view.mip_policy.cert.mode != policy::CertifiedMode::Vipr
            {
                let mut out =
                    run_tree_heur_pass(slot, view, None, 0, assignment.work_cap_sub_ticks, cancel)?;
                heur_ledger.merge_barrier_delta(&out.ledger);
                candidates.append(&mut out.candidates);
            }
        }
    }

    let epoch_delta = slot.state.flush_epoch_output();
    let clock_delta = slot.state.runtime.clock.take_delta();

    Ok(WorkerTaskResult {
        worker_id,
        epoch_delta,
        spawned,
        paused_task,
        candidates,
        separated_cuts,
        heur_ledger,
        last_primals,
        clock_delta,
        #[cfg(feature = "vipr")]
        vipr_fragment: vipr_frag.map(stitch::FragmentBuilder::finish),
    })
}

struct TreeHeurOutput {
    ledger: heur::HeuristicLedger,
    candidates: Vec<search::IncumbentRecord>,
}

fn run_tree_heur_pass(
    slot: &mut WorkerSlot,
    view: &EpochSharedView,
    node_primals: Option<&[f64]>,
    depth: u32,
    budget_sub_ticks: u64,
    cancel: Option<&clock::CancelToken>,
) -> Result<TreeHeurOutput, search::SearchError> {
    let mut out = TreeHeurOutput {
        ledger: heur::HeuristicLedger::new(),
        candidates: Vec::new(),
    };
    let relaxed = node_primals
        .map(|p| space::Relaxed::new(p.to_vec()))
        .or_else(|| {
            view.root_primals
                .as_ref()
                .map(|p| space::Relaxed::new((**p).clone()))
        });
    let gap = match (&view.incumbent_bound, depth) {
        (None, _) => heur::GapStatus::NoIncumbent,
        (Some(_), 0..=4) => heur::GapStatus::Wide,
        (Some(_), _) => heur::GapStatus::Nominal,
    };

    let t0 = slot.state.runtime.clock.spent_sub_ticks();
    let mut h_frame = slot
        .state
        .runtime
        .clock
        .push_frame_sub_ticks(budget_sub_ticks);
    let req = suite::SuiteStageRequest {
        stage: heur::ExecutionStage::Tree,
        model: &view.ctx.problems.kernel_model,
        relaxation: relaxed.as_ref(),
        structure: Some(&view.ctx.problems.structure),
        gap,
        dual_stagnated: heur::DualStagnationState::Nominal,
        tree_nodes_explored: view.nodes_explored,
        metrics: &view.metrics,
        stage_budget_sub_ticks: Some(budget_sub_ticks),
        cancel,
        selected_rules: None,
    };
    let cands = slot.heur_suite.run_stage(req, h_frame.clock_mut())?;
    let _ = h_frame.finish();
    let spent = slot
        .state
        .runtime
        .clock
        .spent_sub_ticks()
        .saturating_sub(t0);
    let sw = slot.heur_suite.last_stage_work();
    let sub_mip_ticks = sw.sub_mip_sub_ticks.min(spent);
    let tree_heur_ticks = spent.saturating_sub(sub_mip_ticks);
    slot.state
        .pending
        .metrics
        .add_phase_sub_ticks(metrics::Phase::TreeHeuristics, tree_heur_ticks);
    if sub_mip_ticks > 0 {
        slot.state
            .pending
            .metrics
            .add_phase_sub_ticks(metrics::Phase::SubMip, sub_mip_ticks);
    }
    if sw.heur_lp_sub_ticks > 0 {
        slot.state.pending.metrics.heur_lp_sub_ticks = slot
            .state
            .pending
            .metrics
            .heur_lp_sub_ticks
            .saturating_add(sw.heur_lp_sub_ticks);
    }

    let cancel_flag = cancel.map(clock::CancelToken::as_atomic);
    for cand in cands {
        let Ok(orig_rats) = view.ctx.problems.postsolve.uncrush_rational(&cand.values) else {
            continue;
        };
        let eval_req = candidate::EvalRequest {
            ctx: &view.ctx,
            lp_policy: &view.mip_policy.lp_bridge,
            incumbent_bound: view.incumbent_bound.as_ref(),
            incumbent_rank: view.incumbent_rank.as_ref(),
            held_limits: view.held_limits.as_slice(),
            cutoff_rule: candidate::CutoffRule::StrictlyLess,
            source: space::lazy::Source::Heuristic,
        };
        let eval_res = candidate::CandidateEvaluator::evaluate(
            eval_req,
            candidate::CandidatePoint::OriginalRational(orig_rats),
            cancel_flag,
            &mut slot.state.runtime.clock,
        );
        if let Some(inc_state) = eval_res.incumbent
            && let Some(rec) = incumbent_from_eval_candidate(
                &view.ctx,
                &inc_state.candidate,
                cand.source,
                cand.slot,
                view.nodes_explored,
                view.level_sub_ticks_at_epoch_start,
            )
        {
            out.candidates.push(rec);
        }
    }

    let delta_outcome = if out.candidates.is_empty() {
        heur::SlotOutcome::NoSolution
    } else {
        heur::SlotOutcome::FoundSolution
    };
    out.ledger.record(heur::LedgerDelta::new(
        policy::HeuristicSlot::GLOBAL,
        spent,
        delta_outcome,
        0,
    ));

    Ok(out)
}

/// Bundled parameters calling [`incumbent_from_heur_candidate`].
pub(crate) struct HeurEvalInput<'a> {
    pub(crate) ctx: &'a state::LevelContext,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) incumbent_bound: Option<&'a number::Rational>,
    pub(crate) held_limits: &'a [number::Rational],
    pub(crate) found_at_node: u64,
    pub(crate) found_work_sub_ticks: u64,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Evaluates and uncrushes a heuristic [`heur::PrimalCandidate`] strictly on the original problem
/// (and active held limits), returning an original-space [`search::IncumbentRecord`] on success.
pub(crate) fn incumbent_from_heur_candidate(
    input: HeurEvalInput<'_>,
    cand: heur::PrimalCandidate,
    clk: &mut clock::DetClock,
) -> Option<search::IncumbentRecord> {
    let orig_rats = input
        .ctx
        .problems
        .postsolve
        .uncrush_rational(&cand.values)
        .ok()?;
    let eval_req = candidate::EvalRequest {
        ctx: input.ctx,
        lp_policy: &input.mip_policy.lp_bridge,
        incumbent_bound: input.incumbent_bound,
        incumbent_rank: None,
        held_limits: input.held_limits,
        cutoff_rule: candidate::CutoffRule::StrictlyLess,
        source: space::lazy::Source::Heuristic,
    };
    let res = candidate::CandidateEvaluator::evaluate(
        eval_req,
        candidate::CandidatePoint::OriginalRational(orig_rats),
        input.cancel.map(clock::CancelToken::as_atomic),
        clk,
    );
    let inc_state = res.incumbent?;

    incumbent_from_eval_candidate(
        input.ctx,
        &inc_state.candidate,
        cand.source,
        cand.slot,
        input.found_at_node,
        input.found_work_sub_ticks,
    )
}

/// Converts a verified [`state::IncumbentCandidate`] cleanly into a full original-space
/// [`search::IncumbentRecord`] with original-problem objective coordinates.
pub(crate) fn incumbent_from_eval_candidate(
    ctx: &state::LevelContext,
    cand: &state::IncumbentCandidate,
    source: heur::CandidateSource,
    slot: policy::HeuristicSlot,
    found_at_node: u64,
    found_work_sub_ticks: u64,
) -> Option<search::IncumbentRecord> {
    let orig_vals = cand.original_rational_values.clone();
    let lvl_objs = check::check_problem(
        &ctx.problems.original_problem,
        &orig_vals,
        check::CheckMode::Integral,
    )
    .ok()?;
    let active_obj = lvl_objs
        .get(ctx.objective.active_slot)
        .cloned()
        .unwrap_or_else(|| cand.active_value.clone());

    Some(search::IncumbentRecord {
        point: heur::PrimalCandidate {
            values: orig_vals,
            objective: active_obj,
            source,
            slot,
        },
        found_at_node,
        found_work_sub_ticks,
        rank_objectives: lvl_objs,
    })
}

/// Generation-checked delta synchronization of `CutPool` rows into a worker LP session.
pub(crate) fn sync_worker_pool_cuts(
    slot: &mut WorkerSlot,
    view: &EpochSharedView,
) -> Result<(), search::SearchError> {
    if !view
        .mip_policy
        .search
        .epoch
        .delta_sync_cuts_and_clauses
        .is_on()
    {
        slot.synced_cuts_rev = view.pool_rev;
        return Ok(());
    }
    if slot.synced_cuts_rev == view.pool_rev {
        return Ok(());
    }

    let t0 = slot.state.runtime.clock.spent_sub_ticks();
    let delta = round::sync_worker_pool_cuts(
        &view.shared_pool,
        &mut slot.worker_cuts,
        view.ctx.objective.active_level,
        None,
    );

    if !delta.forgotten.is_empty() || delta.generation_mismatch_detected {
        let mut fresh_lp = session::LpSession::from_kernel_model(
            &view.ctx.problems.kernel_model,
            view.mip_policy.lp_bridge,
        )?;
        fresh_lp.activate_objective(view.ctx.objective.active_slot)?;
        for rec in &slot.worker_cuts {
            if !rec.deactivated
                && let Some(entry) = view.shared_pool.entry(rec.stamped.row_ref)
                && entry.generation == rec.stamped.generation
            {
                let _ = fresh_lp.append_integer_row(
                    entry.cut.terms(),
                    domain::Range::AtMost(entry.cut.upper()),
                );
            }
        }
        slot.state.relaxation.lp = fresh_lp;
    } else {
        for stamped in delta.added {
            if let Some(entry) = view.shared_pool.entry(stamped.row_ref)
                && entry.generation == stamped.generation
            {
                let _ = slot.state.relaxation.lp.append_integer_row(
                    entry.cut.terms(),
                    domain::Range::AtMost(entry.cut.upper()),
                );
            }
        }
    }

    let sync_ticks = slot
        .state
        .runtime
        .clock
        .spent_sub_ticks()
        .saturating_sub(t0);
    slot.state
        .pending
        .metrics
        .add_phase_sub_ticks(metrics::Phase::RestartLexHandoff, sync_ticks);
    slot.synced_cuts_rev = view.pool_rev;

    Ok(())
}

#[cfg(feature = "vipr")]
fn record_node_step_vipr(
    frag: &mut stitch::FragmentBuilder,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    node: &store::StoredNode,
    spawned: &[store::StoredNode],
    clk: &mut clock::DetClock,
) -> Result<(), search::SearchError> {
    let scope = cert::dag::StepScope::Node(node.id);
    frag.set_scope(scope);

    if spawned.len() == 2
        && let (Some(c0), Some(c1)) = (spawned.first(), spawned.get(1))
        && let Some(delta) = c0.payload.deltas.last()
    {
        let floor = match delta.side {
            domain::Side::Upper => delta.value,
            domain::Side::Lower => delta.value.saturating_sub(1),
        };
        let (down_id, up_id) = match delta.side {
            domain::Side::Upper => (c0.id, c1.id),
            domain::Side::Lower => (c1.id, c0.id),
        };
        frag.open_branch(node.id, delta.column.slot(), floor, down_id, up_id)?;
        return Ok(());
    }

    if spawned.is_empty() {
        let claim = cert_leaf::derive_exact_leaf_with_hint_into_fragment(
            frag,
            &ctx.problems.problem,
            node.id,
            ctx.objective.active_level,
            &mip_policy.lp_bridge,
            None,
            clk,
        )?;
        frag.set_leaf_claim(node.id, claim)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, domain, problem};

    use crate::branch::{reduced_costs, state, worker};
    use crate::cuts::{cut, pool};
    use crate::kernel::{conflict, metrics};
    use crate::policy;

    #[test]
    fn worker_cut_sync_detects_pool_eviction_and_generation_reuse_cleanly() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();

        let mut slot = super::WorkerSlot::new(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
        let mut shared_pool = pool::CutPool::with_capacity(16);
        let proof = cut::CutProof::combined(
            prob.validity(),
            cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
        );
        let c1 = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x0, 1), (x1, 1)],
            1,
            proof.clone(),
        )
        .expect("c1");
        let s1 = shared_pool.insert(c1).expect("insert1");

        let mk_view = |pool_arc: Arc<pool::CutPool>, rev: u64| super::EpochSharedView {
            ctx: Arc::clone(&ctx),
            mip_policy: mip,
            shared_pool: pool_arc,
            pool_rev: rev,
            shared_clauses: Arc::new(conflict::ConflictStore::from_policy(&mip.kernel)),
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            topology: worker::ExecutionTopology::SingleWorker,
            root_primals: None,
            nodes_explored: 0,
            epoch_index: 0,
            metrics: metrics::Metrics::new(),
            level_sub_ticks_at_epoch_start: 0,
            #[cfg(feature = "vipr")]
            vipr_snapshot: None,
        };

        let view1 = mk_view(Arc::new(shared_pool.clone()), 1);
        super::sync_worker_pool_cuts(&mut slot, &view1).expect("sync1");
        assert_eq!(slot.worker_cuts.len(), 1);
        assert_eq!(slot.state.relaxation.lp.dynamic_cut_count(), 1);

        // Evict s1 and insert replacement cut reusing slot 0 with bumped generation.
        let _removed = shared_pool.remove(s1.row_ref);
        let c2 =
            cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x0, 2), (x1, 1)], 2, proof).expect("c2");
        let s2 = shared_pool.insert(c2).expect("insert2");
        assert_eq!(s2.row_ref, s1.row_ref);
        assert!(s2.generation > s1.generation);

        let view2 = mk_view(Arc::new(shared_pool), 2);
        super::sync_worker_pool_cuts(&mut slot, &view2).expect("sync2");
        assert_eq!(slot.worker_cuts.len(), 1);
        assert_eq!(slot.worker_cuts.first().map(|r| r.stamped), Some(s2));
        // Rebuilt LP session must contain strictly the new cut (count = 1), never stale row!
        assert_eq!(slot.state.relaxation.lp.dynamic_cut_count(), 1);
    }
}
