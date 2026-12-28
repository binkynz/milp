//! Canonical merge of one parallel root round, worker by worker in `WorkerId` order.

use std::ops::ControlFlow;

use milp_core::clock;
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, session, verify};

use crate::node_tasks::candidates;
use crate::par_root::{self, root_lp};
use crate::{self as search, clock_merge, commit, node_tasks, root_tasks, waves};

/// Live LP of the furthest `CutLoop` worker, carried across rounds.
#[derive(Default)]
pub(super) struct CutLoopCarry {
    pub(super) advanced: bool,
    pub(super) lp: Option<Box<session::LpSession>>,
}

/// Settled auxiliary LP of a round, with its reduced costs.
pub(super) type AuxResult = (basis::AuxSettlement, Option<verify::RawReducedCostBundle>);

/// Merges the workers of one round as if they had run one after the other, so every point and
/// bound ahead of a stopped worker keeps the time stamp it has under a larger work limit.
pub(super) struct RoundMerge<'a, 'r, 't> {
    pub(super) req: &'a par_root::ParRootRequest<'r>,
    pub(super) targets: &'a mut par_root::ParRootTargets<'t>,
    pub(super) acc: &'a mut par_root::ParRootState,
    pub(super) cut_loop: &'a mut CutLoopCarry,
    pub(super) cut_loop_settled: bool,
    pub(super) cut_loop_paused_race: bool,
    pub(super) aux: Option<AuxResult>,
    pub(super) infeasible: bool,
}

// Adopts and announces a worker's candidates as the round's own.
struct MergeVerifyHost<'a> {
    req: &'a par_root::ParRootRequest<'a>,
    acc: &'a mut par_root::ParRootState,
    global_clock: &'a mut clock::GlobalClock,
    delta: &'a mut metrics::MetricsDelta,
    observer: &'a mut dyn search::SearchObserver,
}

impl candidates::VerifyHost for MergeVerifyHost<'_> {
    fn remaining(&self, _clk: &clock::DetClock) -> Option<u64> {
        search::remaining_work_sub_ticks(self.req.mip_policy, self.global_clock)
    }

    fn input(&self) -> node_tasks::HeurEvalInput<'_> {
        node_tasks::HeurEvalInput {
            ctx: self.req.ctx,
            mip_policy: self.req.mip_policy,
            incumbent_bound: self.acc.incumbent_objective(),
            incumbent_rank: None,
            held_limits: self.req.exact_held,
            found_at_node: 0,
            found_work_sub_ticks: self.global_clock.level_sub_ticks(),
            discovery: search::Discovery::new(
                heur::ExecutionStage::Root,
                metrics::Phase::RootHeuristics,
                self.global_clock.cumulative_sub_ticks(),
            ),
            cancel: self.req.cancel,
        }
    }

    fn charge(&mut self, clk: &mut clock::DetClock) {
        clock_merge::charge_phase(
            clk,
            self.global_clock,
            self.delta,
            metrics::Phase::RootHeuristics,
        );
    }

    fn accept(&mut self, record: search::IncumbentRecord) -> ControlFlow<()> {
        if self
            .acc
            .incumbent_objective()
            .is_none_or(|prev| record.point.objective < *prev)
        {
            commit::announce_incumbent(
                self.observer,
                self.req.ctx.objective.active_level,
                &record,
                self.global_clock.cumulative_sub_ticks(),
            );
            self.acc.adopt_incumbent(record);
        }
        ControlFlow::Continue(())
    }
}

impl RoundMerge<'_, '_, '_> {
    /// Merges the next worker. A stopped worker still pays its work, but yields no events.
    pub(super) fn absorb(&mut self, wout: root_tasks::RootTaskOutput) -> waves::WaveStep {
        self.targets.global_clock.merge_deltas([wout.clock_delta]);
        add_metrics_delta(self.targets.delta, &wout.metrics_delta);
        // Never poison tree LNS cooldowns with misses from unsettled par_root steering rounds,
        // while still preserving CutoffJump outcomes, LNS hits, and sub-MIP cost samples.
        let heur_delta = if wout.role == search::RootTaskRole::DiveWorker {
            wout.artifacts.heur_delta.without_lns_misses()
        } else {
            wout.artifacts.heur_delta
        };
        self.targets.heur_scheduler.merge_delta(&heur_delta);
        self.targets.heur_delta.merge(&heur_delta);

        let live = !wout.stopped_by_stop_frame && self.within_budget();
        if live {
            self.adopt_candidates(wout.artifacts.candidates);
        }

        if !wout.artifacts.fixings.is_empty() {
            // Best-effort parallel worker fixing merge (duplicates ignored).
            let _ = self.targets.fixings.merge_fixings(&wout.artifacts.fixings);
        }
        for cut in wout.artifacts.separated_cuts {
            // Best-effort cut pool hint; duplicate or full-pool rejections are non-fatal.
            let _ = self.targets.cut_pool.insert(cut);
        }

        match wout.role {
            search::RootTaskRole::CutLoop => {
                self.adopt_cut_loop(wout.lp, live);
                if self.infeasible {
                    return waves::WaveStep::Stop;
                }
            }
            search::RootTaskRole::AuxLp => {
                if let Some(settlement) = wout.lp.aux_settlement
                    && self.aux.is_none()
                {
                    self.aux = Some((settlement, wout.lp.reduced_costs));
                }
            }
            search::RootTaskRole::DiveWorker => {}
        }

        waves::WaveStep::Continue(search::remaining_work_sub_ticks(
            self.req.mip_policy,
            self.targets.global_clock,
        ))
    }

    fn within_budget(&self) -> bool {
        matches!(
            search::check_budget(
                self.req.mip_policy,
                self.targets.global_clock,
                self.req.cancel
            ),
            clock::CheckOutcome::Continue
        )
    }

    fn adopt_candidates(&mut self, candidates: Vec<heur::PrimalCandidate>) {
        let cancel = self.req.cancel;
        let mut host = MergeVerifyHost {
            req: self.req,
            acc: self.acc,
            global_clock: self.targets.global_clock,
            delta: self.targets.delta,
            observer: self.targets.observer,
        };
        candidates::verify_candidates_bounded(
            self.targets.det_clock,
            candidates,
            cancel,
            &mut host,
        );
    }

    fn adopt_cut_loop(&mut self, lp: root_tasks::RootLpResult, live: bool) {
        let Some(out) = lp.lp_outcome else {
            return;
        };
        let objective = &self.req.ctx.objective;
        if let Some(sb) = root_lp::safe_bound(&out) {
            let r = objective.bound_from_safe(sb.value());
            if self.acc.best_safe_bound.as_ref().is_none_or(|old| r > *old) {
                self.acc.best_safe_bound = Some(r);
                if live
                    && !matches!(
                        out,
                        session::LpOutcome::Unsolved {
                            cause: milp_simplex::solve::Cause::Cancelled,
                            ..
                        }
                    )
                {
                    search::report_dual_bound(
                        self.targets.observer,
                        objective.active_level,
                        self.acc.best_safe_bound.as_ref(),
                        self.acc.incumbent_objective(),
                        self.targets.global_clock.cumulative_sub_ticks(),
                    );
                }
            }
        }
        if matches!(out, session::LpOutcome::Infeasible { verified: true, .. }) {
            self.infeasible = live;
            return;
        }

        let is_terminal = root_lp::is_settled(&out);
        if !is_terminal && self.cut_loop_settled {
            return;
        }
        if lp.primals.is_some() {
            if matches!(out, session::LpOutcome::Optimal { .. }) {
                self.acc.settled_primals.clone_from(&lp.primals);
            }
            self.acc.steering_primals = lp.primals;
        }
        if lp.basis.is_some() {
            self.acc.best_basis = lp.basis;
            self.cut_loop.advanced = true;
        }
        if lp.lp_session.is_some() {
            let next_has_paused = lp
                .lp_session
                .as_ref()
                .is_some_and(|next| next.has_paused_race());
            let keep_existing = !is_terminal && self.cut_loop_paused_race && !next_has_paused;
            if !keep_existing {
                self.cut_loop.lp = lp.lp_session;
                self.cut_loop.advanced = true;
                self.cut_loop_paused_race = next_has_paused;
            }
        }
        if is_terminal || !self.acc.is_lp_settled() {
            self.acc.last_lp_outcome = Some(out);
        }
        if lp.reduced_costs.is_some() {
            self.acc.best_reduced_costs = lp.reduced_costs;
        }
        self.cut_loop_settled |= is_terminal;
    }
}

fn add_metrics_delta(dst: &mut metrics::MetricsDelta, src: &metrics::MetricsDelta) {
    for (d, &s) in dst
        .phase_sub_ticks
        .iter_mut()
        .zip(src.phase_sub_ticks.iter())
    {
        *d = d.saturating_add(s);
    }
    dst.heur_lp_sub_ticks = dst.heur_lp_sub_ticks.saturating_add(src.heur_lp_sub_ticks);
    dst.node_lp_sub_ticks = dst.node_lp_sub_ticks.saturating_add(src.node_lp_sub_ticks);
    dst.nodes_processed = dst.nodes_processed.saturating_add(src.nodes_processed);
    dst.lp_solves = dst.lp_solves.saturating_add(src.lp_solves);
    dst.simplex_pivots = dst.simplex_pivots.saturating_add(src.simplex_pivots);
    dst.cuts_applied = dst.cuts_applied.saturating_add(src.cuts_applied);
    dst.clauses_learned = dst.clauses_learned.saturating_add(src.clauses_learned);
    dst.tightenings = dst.tightenings.saturating_add(src.tightenings);
    dst.restarts = dst.restarts.saturating_add(src.restarts);
}
