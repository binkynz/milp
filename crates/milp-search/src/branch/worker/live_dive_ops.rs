//! Propagation and branching-candidate selection helpers for live node diving.

use std::sync::atomic::AtomicBool;

use milp_core::problem::{column, objective};
use milp_core::space::{self, lazy};
use milp_core::{clock, domain};
use milp_model::kernel::{dive, propagation, pseudocost as kernel_pc, structure};
use milp_model::policy;

use super::WorkerRelaxation;
use super::live_dive::{LiveDiveChoice, LiveDiveChoiceContext};
use super::step::NodeRunSpec;
use crate::branch::{candidate, state, trail};

pub(super) fn propagate_live_dive_step(
    relax: &mut WorkerRelaxation,
    st: &structure::Structure,
    level_id: objective::LevelId,
    rem_sub_ticks: u64,
    clock: &mut clock::DetClock,
) -> bool {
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
        propagation::PropagateOutcome::Consistent { .. } => true,
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            relax.propagator.sync_from_trail(relax.trail.kernel());
            true
        }
        propagation::PropagateOutcome::Conflict { .. } => false,
    }
}

pub(super) fn collect_live_dive_choices(
    ctx: &LiveDiveChoiceContext<'_>,
    open_int_cols: &mut Vec<usize>,
    clock: &mut clock::DetClock,
) -> Vec<LiveDiveChoice> {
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
        choices.push(LiveDiveChoice {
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
    spec: &NodeRunSpec<'_>,
    lp_policy: &policy::LpBridgePolicy,
    branch_trail: &trail::BranchTrail,
    primal: &[f64],
    cancel: Option<&AtomicBool>,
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
