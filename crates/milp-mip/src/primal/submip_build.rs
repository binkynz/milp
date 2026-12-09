//! Sub-MIP neighborhood building, lightweight presolve, session initialization, and inline
//! execution for [`crate::primal::submip::SubMipRunner`].

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use milp_core::clock;
use milp_core::model::{level, problem};
use milp_core::space::{acceptor, node as space_node};
use milp_lp::structure;
use milp_presolve::{
    outcome as presolve_outcome, postsolve, primal as presolve_primal, scheduler as presolve_sched,
    settings as presolve_settings,
};

use crate::config;
use crate::config::types;
use crate::node::{conflict, pseudocost, state, store, worker};
use crate::primal::submip;
use crate::primal::{self, neighborhood};

const SUBMIP_PRESOLVE_ROUNDS: presolve_settings::Rounds = match presolve_settings::Rounds::new(2) {
    Ok(r) => r,
    Err(_) => presolve_settings::Rounds::DEFAULT,
};
const SUBMIP_PRESOLVE_EFFORT: presolve_settings::Effort = match presolve_settings::Effort::new(4) {
    Ok(e) => e,
    Err(_) => presolve_settings::Effort::DEFAULT,
};
const SUBMIP_SEED_SCRAMBLE: u64 = 0x517C_C1B7_2722_0A95;
const SUBMIP_PRESOLVE_BUDGET_DIVISOR: u64 = 4;
const SUBMIP_MIN_CHUNK_WORK: u64 = 1_024;

struct PresolvedSubMip {
    reduced_problem: Arc<problem::MipProblem>,
    postsolve_map: Arc<postsolve::Postsolve>,
    structure_store: structure::Structure,
    child_problem: Arc<problem::MipProblem>,
    spent_raw: u64,
}

fn identity_submip(child_problem: Arc<problem::MipProblem>, spent_raw: u64) -> PresolvedSubMip {
    PresolvedSubMip {
        reduced_problem: Arc::clone(&child_problem),
        postsolve_map: Arc::new(postsolve::Postsolve::identity()),
        structure_store: structure::Structure::new(),
        child_problem,
        spent_raw,
    }
}

fn from_presolve_outcome(
    out: presolve_outcome::Outcome,
    child_problem: Arc<problem::MipProblem>,
    spent_raw: u64,
) -> Option<PresolvedSubMip> {
    match out {
        presolve_outcome::Outcome::Infeasible(_) => None,
        presolve_outcome::Outcome::Reduced(r) => Some(PresolvedSubMip {
            reduced_problem: Arc::clone(r.problem()),
            postsolve_map: Arc::clone(r.postsolve()),
            structure_store: r.structure().clone(),
            child_problem,
            spent_raw,
        }),
        presolve_outcome::Outcome::Unchanged(_) | presolve_outcome::Outcome::Stopped { .. } | _ => {
            Some(identity_submip(child_problem, spent_raw))
        }
    }
}

fn presolve_child_problem(
    spec: &neighborhood::NeighborhoodSpec<'_>,
    cfg: &config::EngineConfig,
    child_problem: Arc<problem::MipProblem>,
    pre_budget: u64,
    active_pre_clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> Result<PresolvedSubMip, u64> {
    let Ok(mut pset) = cfg.relaxation.presolve.to_presolve_settings() else {
        return Err(0);
    };
    if let presolve_settings::PresolveMode::On(ref mut caps) = pset.mode {
        caps.rounds = SUBMIP_PRESOLVE_ROUNDS;
        caps.effort = SUBMIP_PRESOLVE_EFFORT;
    }
    pset.strengthen = presolve_settings::StrengthenMode::Off;
    pset.structure = presolve_settings::StructureMode::Off;
    let mut pre_frame = active_pre_clock.push_frame(pre_budget);
    let mut sched = presolve_sched::PresolveScheduler::new(pre_frame.clock_mut(), cancel);
    let no_hold = presolve_primal::NoHold::new();
    let acceptance = if child_problem.families().is_empty() {
        acceptor::Acceptance::Every
    } else {
        acceptor::Acceptance::Refusing
    };
    let primary_out = presolve_primal::Presolve::run_scheduled(
        &child_problem,
        pset,
        &no_hold,
        acceptance,
        &mut sched,
    );
    match primary_out {
        presolve_outcome::Outcome::Infeasible(_) => {
            if spec.target.kind == submip::SubMipKind::Rens && !pre_frame.is_expired() {
                let base_boxes = primal::active_bounds_vec(spec.target.problem, spec.target.bounds);
                let tight_only = neighborhood::NeighborhoodSpec {
                    params: neighborhood::NeighborhoodParams {
                        floor_per_mille: types::PerMille::ZERO,
                        ..spec.params
                    },
                    ..*spec
                };
                let Some(relaxed_child) = neighborhood::build_rens_with_mode(
                    &tight_only,
                    &base_boxes,
                    neighborhood::RensFractionalMode::Tighten,
                )
                .or_else(|| {
                    neighborhood::build_rens_with_mode(
                        spec,
                        &base_boxes,
                        neighborhood::RensFractionalMode::LeaveOpen,
                    )
                }) else {
                    return Err(pre_frame.finish());
                };
                let child_prob = Arc::new(relaxed_child);
                let mut retry_sched =
                    presolve_sched::PresolveScheduler::new(pre_frame.clock_mut(), cancel);
                let retry_out = presolve_primal::Presolve::run_scheduled(
                    &child_prob,
                    pset,
                    &no_hold,
                    acceptance,
                    &mut retry_sched,
                );
                let pre_spent = pre_frame.finish();
                from_presolve_outcome(retry_out, child_prob, pre_spent).ok_or(pre_spent)
            } else {
                Err(pre_frame.finish())
            }
        }
        other => {
            let pre_spent = pre_frame.finish();
            from_presolve_outcome(other, child_problem, pre_spent).ok_or(pre_spent)
        }
    }
}

impl submip::SubMipRunner {
    /// Creates a [`submip::SubMipRunner`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Builds the restricted child [`problem::MipProblem`] for `spec`, returning `None` if no
    /// non-trivial neighborhood could be formed.
    #[must_use]
    pub fn build_neighborhood(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
    ) -> Option<problem::MipProblem> {
        let base_boxes = primal::active_bounds_vec(spec.target.problem, spec.target.bounds);
        match spec.target.kind {
            submip::SubMipKind::Rins => neighborhood::build_rins(spec, &base_boxes),
            submip::SubMipKind::Rens => neighborhood::build_rens(spec, &base_boxes),
            submip::SubMipKind::LocalBranching => {
                neighborhood::build_local_branching(spec, &base_boxes)
            }
            submip::SubMipKind::Proximity => neighborhood::build_proximity(spec, &base_boxes),
            submip::SubMipKind::Fixing => neighborhood::build_fixing(spec, &base_boxes),
        }
    }

    /// Opens a chunked inline [`submip::SubMipSession`] for `spec` bounded by `total_budget_raw` and
    /// `cfg.heur.submip.budget.chunk_work`.
    ///
    /// Always configures `ExecutionMode::Inline` and disables nested heuristics/sub-MIPs inside
    /// the child solve to guarantee zero recursive thread-pool dispatch.
    #[must_use]
    pub fn start_session(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
        cfg: &config::EngineConfig,
        total_budget_raw: u64,
    ) -> Option<submip::SubMipSession> {
        self.start_session_with_cancel(spec, cfg, total_budget_raw, None)
    }

    /// Opens a chunked inline [`submip::SubMipSession`] with cooperative cancellation propagated into
    /// child lightweight presolve.
    #[must_use]
    pub fn start_session_with_cancel(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
        cfg: &config::EngineConfig,
        total_budget_raw: u64,
        cancel: Option<&AtomicBool>,
    ) -> Option<submip::SubMipSession> {
        self.start_session_inner(spec, cfg, total_budget_raw, None, cancel)
            .0
    }

    /// Builds a Crossover neighborhood sub-MIP from `spec.hints.solution_pool`.
    #[must_use]
    pub fn build_crossover(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
    ) -> Option<problem::MipProblem> {
        let base_boxes = primal::active_bounds_vec(spec.target.problem, spec.target.bounds);
        neighborhood::build_crossover(spec, &base_boxes)
    }

    /// Builds a Distance-Induced Neighborhood Search (DINS) sub-MIP from LP, incumbent, and
    /// solution pool hints.
    #[must_use]
    pub fn build_dins(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
    ) -> Option<problem::MipProblem> {
        let base_boxes = primal::active_bounds_vec(spec.target.problem, spec.target.bounds);
        neighborhood::build_dins(spec, &base_boxes)
    }

    /// Opens a chunked inline [`submip::SubMipSession`] for a Crossover neighborhood.
    #[must_use]
    pub fn start_crossover_session_with_cancel(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
        cfg: &config::EngineConfig,
        total_budget_raw: u64,
        cancel: Option<&AtomicBool>,
    ) -> Option<submip::SubMipSession> {
        let built_child = self.build_crossover(spec)?;
        self.start_session_from_child(spec, built_child, cfg, total_budget_raw, None, cancel)
            .0
    }

    /// Opens a chunked inline [`submip::SubMipSession`] for a DINS neighborhood.
    #[must_use]
    pub fn start_dins_session_with_cancel(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
        cfg: &config::EngineConfig,
        total_budget_raw: u64,
        cancel: Option<&AtomicBool>,
    ) -> Option<submip::SubMipSession> {
        let built_child = self.build_dins(spec)?;
        self.start_session_from_child(spec, built_child, cfg, total_budget_raw, None, cancel)
            .0
    }

    fn start_session_inner(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
        cfg: &config::EngineConfig,
        total_budget_raw: u64,
        pre_clock_target: Option<&mut clock::WorkClock>,
        cancel: Option<&AtomicBool>,
    ) -> (Option<submip::SubMipSession>, u64) {
        let Some(built_child) = self.build_neighborhood(spec) else {
            return (None, 0);
        };
        self.start_session_from_child(
            spec,
            built_child,
            cfg,
            total_budget_raw,
            pre_clock_target,
            cancel,
        )
    }

    fn start_session_from_child(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
        built_child: problem::MipProblem,
        cfg: &config::EngineConfig,
        total_budget_raw: u64,
        pre_clock_target: Option<&mut clock::WorkClock>,
        cancel: Option<&AtomicBool>,
    ) -> (Option<submip::SubMipSession>, u64) {
        let child_problem = Arc::new(built_child);
        let child_level = match spec.target.kind {
            submip::SubMipKind::Proximity => level::Id::new(0),
            _ => spec.target.active_level,
        };
        let mut child_cfg = config::EngineConfig::without_heuristics()
            .with_seed(cfg.runtime.seed ^ SUBMIP_SEED_SCRAMBLE)
            .with_execution(types::ExecutionMode::Inline);
        child_cfg.control.work.slice.epoch_slice = cfg.control.work.slice.epoch_slice;

        let mut local_pre_clock = clock::WorkClock::new(
            clock::WorkerId::MAIN,
            child_cfg.control.work.family_weights(),
        );
        let pre_using_external = pre_clock_target.is_some();
        let active_pre_clock: &mut clock::WorkClock = match pre_clock_target {
            Some(ext) => ext,
            None => &mut local_pre_clock,
        };
        let presolve_col_cap = match spec.target.kind {
            submip::SubMipKind::Fixing | submip::SubMipKind::Rens | submip::SubMipKind::Rins => {
                primal::SUBMIP_PRESOLVE_COL_CAP
            }
            submip::SubMipKind::LocalBranching | submip::SubMipKind::Proximity => {
                primal::SUBMIP_HAMMING_PRESOLVE_COL_CAP
            }
        };
        let pre_budget = (total_budget_raw / SUBMIP_PRESOLVE_BUDGET_DIVISOR)
            .clamp(
                primal::SUBMIP_PRESOLVE_MIN_BUDGET,
                primal::SUBMIP_PRESOLVE_MAX_BUDGET,
            )
            .min(total_budget_raw);
        let presolved = if cfg.relaxation.presolve.enabled.is_on()
            && child_problem.columns().len() > primal::SUBMIP_MIN_PRESOLVE_COLS
            && child_problem.columns().len() <= presolve_col_cap
        {
            match presolve_child_problem(
                spec,
                cfg,
                child_problem,
                pre_budget,
                active_pre_clock,
                cancel,
            ) {
                Ok(p) => p,
                Err(spent) => return (None, spent),
            }
        } else {
            identity_submip(child_problem, 0)
        };

        let ctx = Arc::new(state::LevelContext::new(
            Arc::clone(&presolved.reduced_problem),
            Arc::clone(&presolved.child_problem),
            presolved.postsolve_map,
            &presolved.structure_store,
            child_level,
            Vec::new(),
        ));
        let Ok(mut worker) = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &child_cfg)
        else {
            return (None, presolved.spent_raw);
        };
        if !pre_using_external {
            for family in clock::CounterFamily::ALL {
                let count = local_pre_clock.view().family_count(family);
                if count > 0 {
                    worker.runtime.clock.record(family, count);
                }
            }
        }
        let mut node_store = store::NodeStore::new();
        let root = store::NodeRecord::new(
            store::NodeId::ROOT,
            None,
            primal::SUBMIP_ROOT_ESTIMATE,
            0,
            0,
            space_node::Lineage::default(),
            Vec::new(),
        );
        node_store.push_frontier(root, &child_cfg.control.memory);

        let chunk_work_raw = cfg
            .search
            .heur
            .submip
            .budget
            .chunk_work
            .get()
            .max(SUBMIP_MIN_CHUNK_WORK);
        let initial_spent = if pre_using_external {
            presolved.spent_raw
        } else {
            0
        };
        let session = submip::SubMipSession {
            spec: submip::SubMipSpec {
                kind: spec.target.kind,
                ctx,
                parent_cols: spec.target.problem.columns().len(),
                config: child_cfg,
                stop_mode: if matches!(
                    spec.target.kind,
                    submip::SubMipKind::Proximity | submip::SubMipKind::Fixing
                ) {
                    submip::SubMipStopMode::StopOnFirst
                } else {
                    submip::SubMipStopMode::ContinueImproving
                },
            },
            state: submip::SubMipRunState {
                worker,
                node_store,
                tables: submip::SubMipTables {
                    pseudocosts: pseudocost::PseudocostTable::new(
                        presolved.reduced_problem.columns().len(),
                    ),
                    clauses: conflict::ConflictClauseStore::default(),
                },
                incumbent: submip::SubMipIncumbent::default(),
            },
            budget: submip::SubMipBudget {
                total_spent_raw: initial_spent,
                total_budget_raw: total_budget_raw.max(1),
                chunk_work_raw,
            },
        };

        (Some(session), initial_spent)
    }

    /// Runs a complete sub-MIP neighborhood inline to completion or budget exhaustion.
    pub fn run_inline(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
        cfg: &config::EngineConfig,
        total_budget_raw: u64,
        clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> submip::SubMipStepOutcome {
        if cancel.is_some_and(|c| c.load(AtomicOrdering::Acquire)) {
            return submip::SubMipStepOutcome::Cancelled { spent_raw: 0 };
        }
        if clock.is_frame_expired() {
            return submip::SubMipStepOutcome::Exhausted { spent_raw: 0 };
        }
        let (maybe_session, pre_spent) =
            self.start_session_inner(spec, cfg, total_budget_raw, Some(clock), cancel);
        let Some(mut session) = maybe_session else {
            return submip::SubMipStepOutcome::Infeasible {
                spent_raw: pre_spent,
            };
        };
        let mut total_delta = pre_spent;
        loop {
            match session.step(clock, cancel) {
                submip::SubMipStepOutcome::Yielded { spent_raw } => {
                    total_delta = total_delta.saturating_add(spent_raw);
                    if spent_raw == 0 || clock.is_frame_expired() {
                        return match session.state.incumbent.best_values {
                            Some(values) => submip::SubMipStepOutcome::Found {
                                values,
                                spent_raw: total_delta,
                            },
                            None => submip::SubMipStepOutcome::Exhausted {
                                spent_raw: total_delta,
                            },
                        };
                    }
                }
                submip::SubMipStepOutcome::Found { values, spent_raw } => {
                    return submip::SubMipStepOutcome::Found {
                        values,
                        spent_raw: total_delta.saturating_add(spent_raw),
                    };
                }
                submip::SubMipStepOutcome::Infeasible { spent_raw } => {
                    return submip::SubMipStepOutcome::Infeasible {
                        spent_raw: total_delta.saturating_add(spent_raw),
                    };
                }
                submip::SubMipStepOutcome::Exhausted { spent_raw } => {
                    return submip::SubMipStepOutcome::Exhausted {
                        spent_raw: total_delta.saturating_add(spent_raw),
                    };
                }
                submip::SubMipStepOutcome::Cancelled { spent_raw } => {
                    return submip::SubMipStepOutcome::Cancelled {
                        spent_raw: total_delta.saturating_add(spent_raw),
                    };
                }
            }
        }
    }
}
