//! Propagation and branching-candidate selection helpers for live node diving.

use milp_core::problem::{column, objective};
use milp_core::space::{self, lazy};
use milp_core::{clock, domain};
use milp_model::kernel::{
    dive, propagation, pseudocost as kernel_pc, structure, trail as kernel_trail,
};
use milp_model::lp_bridge::session;
use milp_model::policy;

use super::live_dive;
use super::step;
use crate::branch::{self, candidate, state, trail};

/// Lexical RAII rollback guard pairing a worker's [`trail::BranchTrail`],
/// [`propagation::Propagation`], and synced-trail cursor during one speculative live-dive step.
///
/// Automatically rolls back all three on early `?` or failed step unless [`Self::commit`] is
/// called. The accompanying LP trail mark is unwound explicitly on non-committed exits so any
/// `lp.undo` error propagates loudly when the step itself returned `Ok`.
pub(super) struct LiveDiveStepGuard<'a> {
    pub(super) relax: &'a mut super::WorkerRelaxation,
    pub(super) local_synced_len: &'a mut usize,
    t_mark: trail::BranchTrailMark,
    p_mark: propagation::Checkpoint,
    saved_synced_len: usize,
    committed: bool,
}

impl<'a> LiveDiveStepGuard<'a> {
    pub(super) fn new(
        relax: &'a mut super::WorkerRelaxation,
        local_synced_len: &'a mut usize,
    ) -> Self {
        let t_mark = relax.trail.mark();
        let p_mark = relax.propagator.mark();
        let saved_synced_len = *local_synced_len;
        Self {
            relax,
            local_synced_len,
            t_mark,
            p_mark,
            saved_synced_len,
            committed: false,
        }
    }

    pub(super) fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for LiveDiveStepGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.relax.trail.rollback_to(self.t_mark);
            self.relax.propagator.rollback_to(self.p_mark);
            *self.local_synced_len = self.saved_synced_len;
        }
    }
}

pub(super) struct SpeculativeStepParams<'a> {
    pub(super) st: &'a structure::Structure,
    pub(super) level_id: objective::LevelId,
    pub(super) search_cap_sub: u64,
    pub(super) dive_pivots: u32,
    pub(super) lp_policy: &'a policy::LpBridgePolicy,
    pub(super) base_lp_req: session::LpRequest,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

/// Pushes one or more speculative dive decisions under [`LiveDiveStepGuard`], propagates, syncs
/// to the LP, and solves. Rolls back trail/propagator/cursor on any conflict, non-optimal LP, or
/// early `?` return while propagating `push_decision` and `lp.undo` errors loudly.
pub(super) fn run_speculative_dive_step(
    relax: &mut super::WorkerRelaxation,
    local_synced_len: &mut usize,
    decisions: &[(column::Id, domain::Side, i64)],
    params: &SpeculativeStepParams<'_>,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<Option<Vec<f64>>, branch::BranchError> {
    let lp_mark = relax.lp.mark();
    let guard = LiveDiveStepGuard::new(relax, local_synced_len);
    let step_res = (|| -> Result<Option<Vec<f64>>, branch::BranchError> {
        let mut push_ok = true;
        for &(col, side, val) in decisions {
            let lit = kernel_trail::Literal::new(col, side, val);
            match guard
                .relax
                .trail
                .push_decision(lit, trail::BoxOrigin::Exact)
            {
                Ok(kernel_trail::TightenOutcome::Conflict) => {
                    push_ok = false;
                    break;
                }
                Ok(
                    kernel_trail::TightenOutcome::Tightened
                    | kernel_trail::TightenOutcome::Unchanged,
                ) => {}
                Err(_) => {
                    return Err(branch::BranchError::InvalidDomainBound {
                        col,
                        lower: val,
                        upper: val,
                    });
                }
            }
        }
        let rem_search = params
            .search_cap_sub
            .saturating_sub(frame.elapsed_sub_ticks());
        let prop_ok = push_ok
            && propagate_live_dive_step(
                guard.relax,
                params.st,
                params.level_id,
                rem_search,
                frame.clock_mut(),
            )?;
        let mut synced_tight = 0_u64;
        let sync_ok = prop_ok
            && trail::sync_trail_entries_to_lp(
                &guard.relax.trail,
                *guard.local_synced_len,
                &mut guard.relax.lp,
                &mut synced_tight,
            )?;
        if sync_ok {
            *guard.local_synced_len = guard.relax.trail.kernel().len();
            let rem_lp = params
                .search_cap_sub
                .saturating_sub(frame.elapsed_sub_ticks())
                .max(1);
            let step_req = params.base_lp_req.with_budget(
                policy::PositiveCount::new(params.dive_pivots, "live_dive_pivots")
                    .unwrap_or(params.lp_policy.max_node_pivots),
                policy::DetBudget::from_sub_ticks(rem_lp).min(params.lp_policy.node_work_cap),
            );
            if let session::LpOutcome::Optimal { primal, .. } =
                guard
                    .relax
                    .lp
                    .solve(step_req, params.cancel, frame.clock_mut())?
            {
                return Ok(Some(primal));
            }
        }

        Ok(None)
    })();

    match step_res {
        Ok(Some(primal)) => {
            guard.commit();
            Ok(Some(primal))
        }
        Ok(None) => {
            drop(guard);
            relax
                .lp
                .undo(lp_mark)
                .map_err(branch::BranchError::Session)?;
            Ok(None)
        }
        Err(err) => {
            drop(guard);
            // Preserve the primary step error; the outer `finish_live_dive_cleanup` still unwinds
            // the dive trail, propagator, and LP marks (surfacing cleanup errors only when
            // `dive_res` is `Ok`).
            let _ = relax.lp.undo(lp_mark);
            Err(err)
        }
    }
}

pub(super) fn propagate_live_dive_step(
    relax: &mut super::WorkerRelaxation,
    st: &structure::Structure,
    level_id: objective::LevelId,
    rem_sub_ticks: u64,
    clock: &mut clock::DetClock,
) -> Result<bool, branch::BranchError> {
    let prop_cap = (rem_sub_ticks / 8)
        .min(clock::DetClock::work_units_to_sub_ticks(2_048))
        .max(1);
    let trail_before = relax.trail.kernel().len();
    let prop_out = {
        let mut pframe = clock.push_frame_sub_ticks(prop_cap);
        let out = relax.propagator.propagate(
            relax.trail.kernel_mut(),
            st,
            level_id,
            None,
            pframe.clock_mut(),
        );
        let _ = pframe.finish();
        out
    };
    relax
        .trail
        .sync_propagated_entries_from(trail_before, trail::BoxOrigin::Exact);

    match prop_out {
        propagation::PropagateOutcome::Consistent { .. } => Ok(true),
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            relax.propagator.sync_from_trail(relax.trail.kernel());
            Ok(true)
        }
        propagation::PropagateOutcome::Conflict { .. } => Ok(false),
        propagation::PropagateOutcome::Invariant(err) => Err(branch::BranchError::Invariant(err)),
    }
}

pub(super) fn collect_live_dive_choices(
    ctx: &live_dive::LiveDiveChoiceContext<'_>,
    open_int_cols: &mut Vec<usize>,
    clock: &mut clock::DetClock,
) -> Vec<live_dive::LiveDiveChoice> {
    let km = &ctx.spec.ctx.problems.kernel_model;
    let st = &ctx.spec.ctx.problems.structure;
    let branch_trail = ctx.branch_trail;
    let columns = km.columns();
    let inspected = open_int_cols.len();
    open_int_cols.retain(|&c| {
        columns.get(c).is_some_and(|spec| {
            branch_trail
                .bounds(spec.id)
                .is_some_and(|b| b.lower() < b.upper())
        })
    });

    let mut choices = Vec::new();
    for &c in open_int_cols.iter() {
        let Some(spec) = columns.get(c) else {
            continue;
        };
        let Some(cbox) = branch_trail.box_of(spec.id) else {
            continue;
        };
        let x = ctx.primal.get(c).copied().unwrap_or(0.0);
        if !x.is_finite() {
            continue;
        }
        let nearest = dive::round_f64_in_box(cbox.lower, cbox.upper, x);
        let frac = (x - (nearest as f64)).abs();
        if frac <= 1e-6 {
            continue;
        }
        let (lo, hi) = dive::box_bounds_i64(&cbox);
        if lo >= hi {
            continue;
        }
        let (fl, ce) = kernel_pc::split_bounds_around_lp(x, lo, hi);
        let down_frac = (x - (fl as f64)).clamp(1e-6, 1.0);
        let up_frac = ((ce as f64) - x).clamp(1e-6, 1.0);
        let closer_up = x - (fl as f64) > 0.5;
        let locks = st.locks.get(spec.id);
        let obj_c = ctx.obj_coeffs.get(c).copied().unwrap_or(0.0);

        let (up_pc, down_pc) = ctx.pc_table.entry(spec.id).map_or((1.0, 1.0), |e| {
            let u = if e.up_obs > 0 {
                (e.up_ema_ppm as f64) / 1_000_000.0
            } else {
                1.0
            };
            let d = if e.down_obs > 0 {
                (e.down_ema_ppm as f64) / 1_000_000.0
            } else {
                1.0
            };
            (u, d)
        });

        let (score, prefer_up) = match ctx.arm {
            dive::DiveArm::Fractional => (frac, closer_up),
            dive::DiveArm::Coefficient => {
                let lock_w = f64::from(locks.down.min(locks.up)) + 1.0;
                (
                    (obj_c.abs() + 1.0) * lock_w * frac,
                    locks.up < locks.down || (locks.up == locks.down && obj_c < 0.0),
                )
            }
            dive::DiveArm::Guided => {
                if let Some(inc_x) = ctx.incumbent_f64.and_then(|inc| inc.get(c).copied()) {
                    ((x - inc_x).abs(), inc_x >= x)
                } else {
                    let du = up_pc * up_frac;
                    let dd = down_pc * down_frac;
                    (du.min(dd), du < dd)
                }
            }
            dive::DiveArm::Pseudocost => {
                let du = up_pc * up_frac;
                let dd = down_pc * down_frac;
                (du.min(dd), du < dd)
            }
            dive::DiveArm::VectorLength => {
                let deg = km.col_linear_entries(spec.id).len().max(1) as f64;
                (deg * (obj_c.abs() + 1.0) * frac, locks.up < locks.down)
            }
            dive::DiveArm::BasisRoom => {
                let span = (hi - lo).max(1) as f64;
                let margin = (x - (lo as f64)).min((hi as f64) - x) / span;
                let lock_pen = f64::from(locks.down.min(locks.up)) + 1.0;
                (
                    lock_pen * (1.0 - margin) * (1.0 + obj_c.abs() * 0.01),
                    locks.up < locks.down || (locks.up == locks.down && obj_c < 0.0),
                )
            }
            dive::DiveArm::Conflict => {
                let conf_deg = st.cliques.cliques_of(spec.id).len()
                    + st.implications.edges_of(spec.id).len()
                    + km.col_cardinality_slots(spec.id).len();
                (frac / ((conf_deg as f64) + 1.0), closer_up)
            }
            dive::DiveArm::Linesearch => {
                if let Some(r_val) = ctx.root_point.and_then(|rp| rp.get(c).copied()) {
                    let diff = x - r_val;
                    if diff > 1e-6 {
                        (up_frac / diff, true)
                    } else if diff < -1e-6 {
                        (down_frac / (-diff), false)
                    } else {
                        (1e9 + frac, closer_up)
                    }
                } else if let Some(inc_x) = ctx.incumbent_f64.and_then(|inc| inc.get(c).copied())
                    && (x - inc_x).abs() > 1e-6
                {
                    let ray = (x - inc_x).abs();
                    (frac / ray.max(0.05), inc_x >= x)
                } else {
                    (frac, closer_up)
                }
            }
        };

        let (primary_side, primary_val, alt_side, alt_val) = if prefer_up {
            (domain::Side::Lower, ce, domain::Side::Upper, fl)
        } else {
            (domain::Side::Upper, fl, domain::Side::Lower, ce)
        };
        choices.push(live_dive::LiveDiveChoice {
            score,
            col: c,
            primary_side,
            primary_val,
            alt_side,
            alt_val,
        });
    }

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(inspected.saturating_add(choices.len()).max(1)).unwrap_or(u64::MAX),
    );
    choices.sort_by(|a, b| a.score.total_cmp(&b.score).then_with(|| a.col.cmp(&b.col)));

    choices
}

pub(super) fn verify_live_dive_integral(
    spec: &step::NodeRunSpec<'_>,
    lp_policy: &policy::LpBridgePolicy,
    branch_trail: &trail::BranchTrail,
    primal: &[f64],
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<state::IncumbentState> {
    let km = &spec.ctx.problems.kernel_model;
    let ncols = km.num_cols();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.max(1)).unwrap_or(u64::MAX),
    );

    let mut int_vals = Vec::with_capacity(ncols);
    for (idx, col_spec) in km.columns().iter().enumerate() {
        let val = if col_spec.integrality == column::Integrality::Integer {
            let x = primal.get(idx).copied().unwrap_or(0.0);
            if let Some(cbox) = branch_trail.box_of(col_spec.id) {
                dive::round_f64_in_box(cbox.lower, cbox.upper, x)
            } else {
                0
            }
        } else {
            0
        };
        int_vals.push(val);
    }

    let cutoff_rule = if spec.ctx.objective.position == objective::Position::Earlier
        || spec.ctx.objective.active_slot.saturating_add(1)
            < spec.ctx.problems.problem.objectives().levels().count()
    {
        candidate::CutoffRule::AtMost
    } else {
        candidate::CutoffRule::StrictlyLess
    };

    let eval_req = candidate::EvalRequest {
        ctx: spec.ctx,
        lp_policy,
        incumbent_bound: spec.incumbent_bound,
        incumbent_rank: spec.incumbent_rank,
        incumbent_exact_rank: None,
        held_limits: spec.held_limits,
        cutoff_rule,
        source: lazy::Source::Heuristic,
    };
    let res = candidate::CandidateEvaluator::evaluate(
        eval_req,
        candidate::CandidatePoint::ReducedIntegral(space::Point::new(int_vals)),
        cancel,
        clock,
    );

    res.incumbent
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, domain, problem};
    use milp_model::kernel::{model, propagation, structure, trail as kernel_trail};
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    use crate::branch::{self, trail, worker};

    #[test]
    fn propagate_live_dive_step_returns_invariant_on_trail_column_error() {
        let mut mb = problem::builder::Builder::new();
        let x = mb.add_binary().unwrap();
        let y = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            problem::objective::Sense::Minimize,
            vec![(x, 1), (y, 1)],
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .unwrap();
        let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());

        let mut short_mb = problem::builder::Builder::new();
        let sx = short_mb.add_binary().unwrap();
        short_mb
            .add_level(
                problem::objective::Sense::Minimize,
                vec![(sx, 1)],
                0_i64,
                problem::objective::HoldRule::exact(),
            )
            .unwrap();
        let short_km = model::Model::from_problem(&short_mb.build().unwrap()).unwrap();
        let mut short_bt = trail::BranchTrail::from_model(&short_km);
        let _ = short_bt
            .push_decision(kernel_trail::Literal::upper(sx, 0), trail::BoxOrigin::Exact)
            .unwrap();

        let lp =
            session::LpSession::from_kernel_model(&short_km, policy::LpBridgePolicy::default())
                .unwrap();
        let mut relax = worker::WorkerRelaxation {
            trail: short_bt,
            lp,
            propagator: propagation::Propagation::new(km),
            sym_prop: None,
        };
        let st = structure::Structure::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let res = super::propagate_live_dive_step(
            &mut relax,
            &st,
            problem::objective::LevelId::new(0),
            100_000,
            &mut clk,
        );
        assert!(
            matches!(res, Err(branch::BranchError::Invariant(_))),
            "expected BranchError::Invariant, got {res:?}"
        );
    }
}
