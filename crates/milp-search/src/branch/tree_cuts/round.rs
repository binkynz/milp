//! Tree-node cutting-plane and fractional-lazy separation round execution.

use std::sync::{Arc, Weak};

use milp_core::clock;
use milp_core::invariant;
use milp_core::problem;
use milp_core::space::{self, validity};
use milp_core::util;
use milp_cuts::control::{self as scheduler, round};
use milp_cuts::env as separate;
use milp_cuts::{exact, pool, separator, settings};
use milp_exact::{number, value};
use milp_model::kernel::{cut, metrics, structure};
use milp_model::lp_bridge::{basis, session};
use milp_model::{ablation, policy};
use milp_simplex::solve as simplex_solve;

use crate::branch::{self, candidate_lazy, eval, trail};
use crate::cut_apply;

/// Reusable per-worker scratch buffers for tree-node cut separation rounds.
#[derive(Debug, Default)]
pub(crate) struct NodeCutScratch {
    col_sides: Vec<exact::BoundSides>,
    row_sides: Vec<exact::BoundSides>,
    row_sides_prob: Option<Weak<problem::Problem>>,
    active_entries: Vec<pool::PoolEntry>,
}

impl NodeCutScratch {
    /// Fills the node's column sides, and the row sides unless they already belong to `prob`.
    fn refresh_sides(&mut self, prob: &Arc<problem::Problem>, trail: &trail::BranchTrail) {
        eval::fill_column_sides(prob, trail, &mut self.col_sides);
        let row_sides_cached =
            self.row_sides_prob.as_ref().is_some_and(|w| {
                w.strong_count() > 0 && std::ptr::eq(w.as_ptr(), Arc::as_ptr(prob))
            }) && self.row_sides.len() == prob.constraints().len();
        if !row_sides_cached {
            eval::fill_linear_row_sides(prob, &mut self.row_sides);
            self.row_sides_prob = Some(Arc::downgrade(prob));
        }
    }

    /// Clones the active pool entries valid at `req.node`, returning how many were tested.
    fn collect_active(
        &mut self,
        cut_pool: &pool::CutPool,
        req: &super::NodeCutRoundRequest<'_>,
    ) -> u64 {
        let mut pool_scanned: u64 = 0;
        self.active_entries.clear();
        self.active_entries.extend(
            cut_pool
                .active_iter()
                .filter(|entry| {
                    pool_scanned = pool_scanned.saturating_add(1);
                    structure::is_valid_at(
                        entry.cut().validity(),
                        req.ctx.objective.active_level,
                        Some(&req.node.tree.lineage),
                    )
                })
                .cloned(),
        );

        pool_scanned
    }
}

pub(crate) struct NodeCutRoundRuntime<'a> {
    pub(crate) cut_pool: &'a mut pool::CutPool,
    pub(crate) controller: &'a mut scheduler::CutLoopController,
    pub(crate) budget: scheduler::RoundBudget,
    pub(crate) metrics_delta: &'a mut metrics::MetricsDelta,
    pub(crate) clock: &'a mut clock::DetClock,
    pub(crate) rc_raw_cutoff: Option<number::Rational>,
    pub(crate) ablation: Option<&'a ablation::AblationOverrides>,
    pub(crate) scratch: &'a mut NodeCutScratch,
}

/// What one node round has produced so far.
#[derive(Default)]
struct RoundProgress {
    out: super::NodeCutRoundResult,
    stats: super::NodeCutRoundStats,
    pre_cut_basis: Option<basis::BasisState>,
    applied_any: bool,
}

pub(crate) fn run_node_cut_round_with_controller(
    req: super::NodeCutRoundRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    rt: &mut NodeCutRoundRuntime<'_>,
) -> Result<
    (
        super::NodeCutRoundResult,
        super::NodeCutRoundStats,
        Option<basis::BasisState>,
    ),
    branch::BranchError,
> {
    let mut round = RoundProgress::default();

    if !rt.budget.exhausted() && !clock::CancelToken::any_cancelled(req.cancel) {
        round.separate_and_apply(&req, trail, lp, rt)?;
    }

    if candidate_lazy::LazyEvaluator::has_fractional_families(&req.ctx.problems.original_problem) {
        round.apply_fractional_lazy(&req, lp, rt)?;
    }

    // Lazy rows that already proved the node infeasible leave nothing to re-solve.
    if round.applied_any && round.out.resolved_lp.is_none() {
        round.resolve(&req, lp, rt)?;
    }

    Ok((round.out, round.stats, round.pre_cut_basis))
}

/// Separates cuts at the node's LP point over the active pool entries valid there, returning the
/// outcome with the nonzero cap it ran under.
fn separate(
    req: &super::NodeCutRoundRequest<'_>,
    lp: &mut session::LpSession,
    rt: &mut NodeCutRoundRuntime<'_>,
    node_guard: validity::ValidityGuard,
    sep_before: u64,
    stats: &mut super::NodeCutRoundStats,
) -> (round::CutRoundOutcome, usize) {
    let prob = &req.ctx.problems.problem;
    let scope = separate::SeparationScope::guarded(node_guard, req.ctx.objective.active_level)
        .with_lineage(Some(&req.node.tree.lineage));

    let pool_scanned = rt.scratch.collect_active(rt.cut_pool, req);
    let active_entries = &rt.scratch.active_entries;
    let col_sides = &rt.scratch.col_sides;
    let row_sides = &rt.scratch.row_sides;
    let (_, _, dyn_total_slots) = lp.dynamic_cut_footprint();
    let active_dyn_rows = lp.active_dynamic_cut_rows();
    let dyn_rows_count = active_dyn_rows.len();
    let dyn_rows_nnz: usize = active_dyn_rows
        .iter()
        .map(|r| r.terms.len())
        .fold(0_usize, usize::saturating_add);
    stats.added_rows = dyn_rows_count;
    stats.added_nnz = dyn_rows_nnz;
    let initial_rows = prob.constraints().linear_count().max(1);
    let initial_nnz = req.ctx.problems.kernel_model.total_nnz().max(1);
    rt.controller.set_density_baseline(
        initial_rows,
        initial_nnz,
        initial_rows.saturating_add(dyn_rows_count),
        initial_nnz.saturating_add(dyn_rows_nnz),
    );
    // The column and row sides built above, every pool entry tested for validity, each
    // active entry cloned with its terms, all dynamic cut slots, and active dynamic cut nnz.
    let cloned_terms = active_entries
        .iter()
        .map(|entry| util::sat_u64(entry.cut().terms().len()))
        .fold(0_u64, u64::saturating_add);
    let setup_scanned = [
        util::sat_u64(col_sides.len()),
        util::sat_u64(row_sides.len()),
        pool_scanned,
        util::sat_u64(active_entries.len()),
        cloned_terms,
        util::sat_u64(dyn_total_slots),
        util::sat_u64(dyn_rows_nnz),
    ]
    .into_iter()
    .fold(0_u64, u64::saturating_add);
    if setup_scanned > 0 {
        rt.clock.record(clock::CounterFamily::Scan, setup_scanned);
    }

    let active_snaps = cut_apply::active_snapshots(active_entries);
    let mapping = cut_apply::tableau_mapping_by_signature(active_entries, active_dyn_rows);
    let mut round_budget = rt.budget;
    round_budget.work_remaining = round_budget
        .work_remaining
        .saturating_sub(rt.clock.spent_sub_ticks().saturating_sub(sep_before));
    round_budget.nnz_remaining = round_budget
        .nnz_remaining
        .min(cut_apply::hard_nnz_headroom(initial_nnz, dyn_rows_nnz));

    let round_input = round::CutRoundInput::new(
        separate::ModelContext::new(prob, &req.ctx.problems.structure),
        separate::RelaxationState::new(col_sides, row_sides, req.primals),
        scope,
        round_budget,
        settings::CutSettings::from_policy(req.cuts_policy),
    )
    .with_certified(policy::CertifiedMode::Off)
    .with_ablation(rt.ablation)
    .with_lp_footprint(initial_nnz, dyn_rows_nnz);
    let round_out = round::CutRound::new(req.cuts_policy).run_with_controller(
        round_input,
        &active_snaps,
        Some(round::TableauInput {
            session: lp,
            mapping: &mapping,
        }),
        rt.cut_pool,
        rt.controller,
        rt.clock,
    );

    (round_out, round_budget.nnz_remaining)
}

fn separation_fault(err: &separator::CutError) -> branch::BranchError {
    let site = match err {
        separator::CutError::UnknownFamily { .. } => &"branch::tree_cuts::round::unknown_family",
        separator::CutError::InvalidCut(_) => &"branch::tree_cuts::round::invalid_cut",
        separator::CutError::SinkRejected(_) => &"branch::tree_cuts::round::sink_rejected",
    };

    branch::BranchError::Invariant(invariant::Error::new(site))
}

impl RoundProgress {
    fn separate_and_apply(
        &mut self,
        req: &super::NodeCutRoundRequest<'_>,
        trail: &trail::BranchTrail,
        lp: &mut session::LpSession,
        rt: &mut NodeCutRoundRuntime<'_>,
    ) -> Result<(), branch::BranchError> {
        let sep_before = rt.clock.spent_sub_ticks();
        rt.scratch.refresh_sides(&req.ctx.problems.problem, trail);
        let node_guard = eval::node_guard(req.ctx, req.node, trail).ok_or_else(|| {
            branch::BranchError::Invariant(invariant::Error::new(
                &"branch::tree_cuts::round::node_guard",
            ))
        })?;
        let (round_out, pass_nnz_cap) =
            separate(req, lp, rt, node_guard, sep_before, &mut self.stats);
        if let Some(err) = round_out.error {
            return Err(separation_fault(&err));
        }
        rt.scratch.active_entries.clear();
        let sep_delta = rt.clock.spent_sub_ticks().saturating_sub(sep_before);
        rt.metrics_delta
            .add_phase_sub_ticks(metrics::Phase::TreeCuts, sep_delta);
        self.stats.sep_work = sep_delta;
        self.stats.structural_skipped_mask = round_out.structural_skipped_mask;

        for (slot, count) in cut::SeparatorSlot::ALL
            .into_iter()
            .zip(round_out.generated_by_family)
        {
            if count.is_some() {
                self.stats.ran_family_mask |= 1_u32 << slot.bit();
            }
        }

        let batch = cut_apply::collect_bounded_batch(
            rt.cut_pool,
            &round_out.pool_hits,
            &round_out.accepted,
            &round_out.pool_refs,
            pass_nnz_cap,
            false,
            |_| true,
        );
        if !batch.is_empty() && !clock::CancelToken::any_cancelled(req.cancel) {
            self.capture_basis_once(lp);
            let applied = cut_apply::append_and_bind(lp, rt.cut_pool, batch)
                .map_err(branch::BranchError::Session)?;
            self.record_applied(applied, node_guard, req.primals);
        }

        Ok(())
    }

    /// Keeps the basis from before the first row this round appends.
    fn capture_basis_once(&mut self, lp: &mut session::LpSession) {
        if self.pre_cut_basis.is_none() {
            self.pre_cut_basis = Some(lp.capture_basis(basis::CaptureWeights::Include));
        }
    }

    fn record_applied(
        &mut self,
        applied: Vec<cut_apply::AppliedCut>,
        node_guard: validity::ValidityGuard,
        primals: &[f64],
    ) {
        let stats = &mut self.stats;
        let mut newly_applied = 0_u64;
        for item in applied {
            let Some(stamped) = item.stamped else {
                continue;
            };
            let cut_ref = &item.cut;
            self.out.applied_cut_refs.push(stamped.row_ref);
            self.applied_any = true;
            stats.applied_total = stats.applied_total.saturating_add(1);
            stats.nnz_applied = stats.nnz_applied.saturating_add(cut_ref.support());
            let slot_idx = cut_ref.slot().bit() as usize;
            if let Some(dst) = stats.applied_by_slot.get_mut(slot_idx) {
                *dst = dst.saturating_add(1);
            }
            let eff = cut_ref.efficacy(primals);
            if eff.is_finite()
                && eff >= 0.0
                && let Some(dst_eff) = stats.efficacy_sum_by_slot.get_mut(slot_idx)
            {
                *dst_eff += eff;
            }
            if item.is_new {
                newly_applied = newly_applied.saturating_add(1);
                if item.cut.proof().guard().can_emit_globally()
                    && node_guard.validity().covers(item.cut.validity())
                {
                    self.out.emitted_cuts.push(item.cut);
                }
            }
        }
        self.out.cuts_applied_count = newly_applied;
    }

    /// Separates the original problem's fractional lazy rows, settling `out.resolved_lp` when
    /// they prove the node infeasible.
    fn apply_fractional_lazy(
        &mut self,
        req: &super::NodeCutRoundRequest<'_>,
        lp: &mut session::LpSession,
        rt: &mut NodeCutRoundRuntime<'_>,
    ) -> Result<(), branch::BranchError> {
        let relaxed_orig = req
            .ctx
            .problems
            .postsolve
            .uncrush_relaxed(&space::Relaxed::new(req.primals.to_vec()))
            .unwrap_or_else(|_| space::Relaxed::new(req.primals.to_vec()));
        let sep_lazy = candidate_lazy::LazyEvaluator::separate_fractional(
            &req.ctx.problems.original_problem,
            &relaxed_orig,
            rt.clock,
        );
        if sep_lazy.rows.is_empty() {
            return Ok(());
        }
        self.capture_basis_once(lp);
        match candidate_lazy::apply_lazy_rows_to_lp(
            &sep_lazy.rows,
            req.ctx,
            rt.cut_pool,
            lp,
            req.node.tree.generation,
            rt.clock,
        )? {
            candidate_lazy::LazyCutApplyOutcome::ProvedInfeasible => {
                self.out.resolved_lp = Some(session::LpOutcome::Infeasible {
                    verified: true,
                    margin: value::Value::from_i128(1),
                });
            }
            candidate_lazy::LazyCutApplyOutcome::Applied {
                applied_refs,
                newly_minted_cuts,
                appended_rows,
                ..
            } => {
                if appended_rows > 0 {
                    self.applied_any = true;
                    self.stats.applied_total =
                        self.stats.applied_total.saturating_add(appended_rows);
                }
                self.out.applied_cut_refs.extend(applied_refs);
                self.out.emitted_cuts.extend(
                    newly_minted_cuts
                        .into_iter()
                        .filter(|cut| cut.proof().guard().can_emit_globally()),
                );
            }
            candidate_lazy::LazyCutApplyOutcome::Unrepresentable => {}
        }

        Ok(())
    }

    /// Re-solves the relaxation over the appended rows within the remaining frame.
    fn resolve(
        &mut self,
        req: &super::NodeCutRoundRequest<'_>,
        lp: &mut session::LpSession,
        rt: &mut NodeCutRoundRuntime<'_>,
    ) -> Result<(), branch::BranchError> {
        let clock = &mut *rt.clock;
        let rc_raw_cutoff = rt.rc_raw_cutoff.as_ref();
        if clock.is_frame_expired() || clock.frame_budget_remaining_sub_ticks() == Some(0) {
            self.out.resolved_lp = Some(session::LpOutcome::Unsolved {
                cause: simplex_solve::Cause::Budget,
                bound: None,
            });
            return Ok(());
        }
        let lp_pol = lp.policy();
        let remaining_frame = clock.frame_budget_remaining_sub_ticks();
        let lp_work = remaining_frame.map_or(lp_pol.node_work_cap, |rem| {
            policy::DetBudget::from_sub_ticks(lp_pol.node_work_cap.sub_ticks().min(rem))
        });
        let lp_req = session::LpRequest::from_policy(&lp_pol)
            .with_budget(lp_pol.max_node_pivots, lp_work)
            .with_cutoff(req.lp_cutoff)
            .with_reduced_costs(if rc_raw_cutoff.is_some() {
                policy::Switch::On
            } else {
                policy::Switch::Off
            });
        let lp_before = clock.spent_sub_ticks();
        let next_outcome = if let Some(rem) = remaining_frame {
            let mut lp_frame = clock.push_frame_sub_ticks(rem);
            let res = lp
                .solve_with_rc_cutoff(lp_req, rc_raw_cutoff, req.cancel, lp_frame.clock_mut())
                .map_err(branch::BranchError::Session)?;
            let _ = lp_frame.finish();
            res
        } else {
            lp.solve_with_rc_cutoff(lp_req, rc_raw_cutoff, req.cancel, clock)
                .map_err(branch::BranchError::Session)?
        };
        let lp_delta = clock.spent_sub_ticks().saturating_sub(lp_before);
        let metrics_delta = &mut *rt.metrics_delta;
        metrics_delta.lp_solves = metrics_delta.lp_solves.saturating_add(1);
        metrics_delta.simplex_pivots = metrics_delta
            .simplex_pivots
            .saturating_add(lp.last_solve_pivots());
        metrics_delta.add_phase_sub_ticks(metrics::Phase::NodeLp, lp_delta);
        metrics_delta.node_lp_sub_ticks = metrics_delta.node_lp_sub_ticks.saturating_add(lp_delta);
        self.stats.lp_resolve_work = lp_delta;
        self.out.resolved_lp = Some(next_outcome);

        Ok(())
    }
}
