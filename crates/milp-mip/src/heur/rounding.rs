//! Lock-, activity-, and propagation-guided LP and trivial pre-LP rounding
//! heuristics.
//!
//! Covers fast nearest/lock/objective rounding with domain propagation along
//! fractional integer coordinates, falling back to coordinate interval sweep
//! repair and continuous exact LP completion before accepting any candidate.

use std::sync::Arc;

use milp_core::{clock, domain, problem, space};

use crate::heur::{interval_sweep, row_eval, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::{heur, policy};

/// Number of deterministic rounding polarity strategies explored when budget holds.
const ROUNDING_MODES: usize = 3;

/// Runs relaxation rounding (or pre-LP box/lock corner rounding when `relaxation`
/// is absent), metered on `clock`.
pub fn run_rounding(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    stage: heur::ExecutionStage,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(None);
    }
    let source = if stage == heur::ExecutionStage::PreLp {
        heur::CandidateSource::PreLpTrivial
    } else {
        heur::CandidateSource::Rounding
    };
    let slot = heur::ledger::RuleFamily::Rounding.slot();
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(None);
    }

    let obj_coeffs = verify::objective_coeffs_i64(km);
    let relaxed = verify::relaxation_values(km, relaxation);
    let mut best: Option<heur::PrimalCandidate> = None;

    // Fast path: check already-integral LP relaxation directly before model propagation.
    if relaxation.is_some()
        && let Some(cand) =
            try_direct_integral_lp(km, &relaxed, lp_policy, source, slot, cancel, clock)?
    {
        best = Some(cand);
    }

    let km_arc = Arc::new(km.clone());
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    let mut root_trail = trail::Trail::from_model(km);
    let level_id = km
        .levels()
        .first()
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let init_prop_cap = u64::try_from(ncols.clamp(512, 4_096))
        .unwrap_or(512)
        .saturating_mul(2_048);
    let initial_prop_ok = {
        let mut pframe = clock.push_frame_sub_ticks(init_prop_cap.max(1));
        let out = prop.propagate(&mut root_trail, st, level_id, None, pframe.clock_mut());
        let _ = pframe.finish();
        match out {
            propagation::PropagateOutcome::Consistent { .. } => true,
            propagation::PropagateOutcome::BudgetExpired { .. } => {
                root_trail = trail::Trail::from_model(km);
                false
            }
            propagation::PropagateOutcome::Conflict { .. } => return Ok(best),
        }
    };

    // Order integer columns by lock imbalance + fractionality for deterministic propagation rounding.
    let mut order: Vec<(u64, usize)> = km
        .columns()
        .iter()
        .enumerate()
        .filter(|(_, s)| s.integrality == problem::column::Integrality::Integer)
        .map(|(col, spec)| {
            let rx = relaxed.get(col).copied().unwrap_or(0.0);
            let frac = (rx - rx.round()).abs();
            let locks = st.locks.get(spec.id);
            let lock_diff = locks.up.abs_diff(locks.down);
            let key = if frac > 1e-6 {
                u64::from(u32::MAX - lock_diff.min(u32::MAX / 2))
            } else {
                u64::MAX - u64::from(lock_diff)
            };
            (key, col)
        })
        .collect();
    order.sort_unstable();

    let prop_budget_sub_ticks = u64::try_from(ncols.clamp(512, 4_096))
        .unwrap_or(512)
        .saturating_mul(1_024);

    for mode in 0..ROUNDING_MODES {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let mut cur_trail = root_trail.clone();
        prop.sync_from_trail(&cur_trail);

        let mut conflict = false;
        let mut prop_spent_sub_ticks = 0_u64;
        let mut prop_active = initial_prop_ok;
        let mut vals = vec![0_i64; ncols];
        clock.record(
            clock::CounterFamily::Polish,
            u64::try_from(order.len().div_ceil(16).max(1)).unwrap_or(1),
        );
        for &(_, col) in &order {
            if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                conflict = true;
                break;
            }

            let Some(spec) = km.columns().get(col) else {
                continue;
            };
            let Some(cbox) = cur_trail.box_of(spec.id) else {
                continue;
            };
            let (lo, hi) = verify::box_bounds_i64(&cbox);
            let rx = relaxed.get(col).copied().unwrap_or(0.0);
            let obj_c = obj_coeffs.get(col).copied().unwrap_or(0);
            let locks = st.locks.get(spec.id);

            let primary = pick_rounding_target(&cbox, rx, obj_c, locks, mode);
            if lo == hi {
                if let Some(target) = vals.get_mut(col) {
                    *target = primary;
                }
                continue;
            }
            if !prop_active || prop_spent_sub_ticks >= prop_budget_sub_ticks {
                if let Some(target) = vals.get_mut(col) {
                    *target = primary;
                }
                continue;
            }

            let alt = if primary > lo {
                lo
            } else {
                hi.min(lo.saturating_add(1))
            };
            let mut assigned = false;
            for &try_val in &[primary, alt] {
                if try_val < lo || try_val > hi {
                    continue;
                }
                let mark = cur_trail.mark();
                let ok_lo = try_val == lo
                    || cur_trail.push_decision(trail::Literal {
                        column: spec.id,
                        side: domain::Side::Lower,
                        value: try_val,
                    }) != Ok(trail::TightenOutcome::Conflict);
                let ok_hi = ok_lo
                    && (try_val == hi
                        || cur_trail.push_decision(trail::Literal {
                            column: spec.id,
                            side: domain::Side::Upper,
                            value: try_val,
                        }) != Ok(trail::TightenOutcome::Conflict));

                if ok_hi {
                    let rem_prop = prop_budget_sub_ticks.saturating_sub(prop_spent_sub_ticks);
                    let mut pframe = clock.push_frame_sub_ticks(rem_prop.max(1));
                    let prop_out =
                        prop.propagate(&mut cur_trail, st, level_id, None, pframe.clock_mut());
                    let step_prop_spent = pframe.finish();
                    prop_spent_sub_ticks = prop_spent_sub_ticks.saturating_add(step_prop_spent);
                    match prop_out {
                        propagation::PropagateOutcome::Consistent { .. } => {
                            if let Some(target) = vals.get_mut(col) {
                                *target = try_val;
                            }
                            assigned = true;
                            break;
                        }
                        propagation::PropagateOutcome::Conflict { .. } => {
                            cur_trail.rollback_to(mark);
                            prop.sync_from_trail(&cur_trail);
                        }
                        propagation::PropagateOutcome::BudgetExpired { .. } => {
                            cur_trail.rollback_to(mark);
                            prop.sync_from_trail(&cur_trail);
                            prop_active = false;
                            break;
                        }
                    }
                } else {
                    cur_trail.rollback_to(mark);
                }
            }
            if !assigned && let Some(target) = vals.get_mut(col) {
                *target = primary;
            }
        }

        if conflict {
            continue;
        }

        // Apply coordinate interval sweep repair within a bounded sub-frame so one mode cannot
        // exhaust the rounding budget and block LP completion or subsequent rounding strategies.
        let sweep_cap_sub = u64::try_from(km.num_linear().clamp(512, 8_192))
            .unwrap_or(512)
            .saturating_mul(1_024);
        let mut frame = clock.push_frame_sub_ticks(sweep_cap_sub);
        let (all_satisfied, expired) = if let Some(mut inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(km, &vals, &mut frame)
        {
            if !inc.is_all_satisfied() {
                let _ = interval_sweep::sweep_in_place(
                    km,
                    cur_trail.boxes(),
                    &mut vals,
                    &mut inc,
                    &obj_coeffs,
                    2,
                    &mut frame,
                );
            }
            (inc.is_all_satisfied(), frame.is_expired())
        } else {
            (false, true)
        };
        let _ = frame.finish();
        if expired && !all_satisfied {
            continue;
        }

        if let Some(cand) =
            verify::complete_and_verify_i64(km, &vals, lp_policy, source, slot, cancel, clock)?
        {
            let better = best
                .as_ref()
                .is_none_or(|prev| cand.objective < prev.objective);
            if better {
                best = Some(cand);
            }
        }
    }

    Ok(best)
}

fn try_direct_integral_lp(
    km: &model::Model,
    relaxed: &[f64],
    lp_policy: &policy::LpBridgePolicy,
    source: heur::CandidateSource,
    slot: policy::HeuristicSlot,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let mut vals = Vec::with_capacity(km.num_cols());
    for (col, spec) in km.columns().iter().enumerate() {
        let rx = relaxed.get(col).copied().unwrap_or(0.0);
        if spec.integrality == problem::column::Integrality::Integer {
            let rounded = rx.round();
            if (rx - rounded).abs() > 1e-7 {
                return Ok(None);
            }
            vals.push(verify::round_f64_in_box(spec.lower, spec.upper, rx));
        } else {
            vals.push(0);
        }
    }

    verify::complete_and_verify_i64(km, &vals, lp_policy, source, slot, cancel, clock)
}

fn pick_rounding_target(
    cbox: &trail::ColBox,
    relaxed_val: f64,
    obj_coeff: i64,
    locks: structure::LockCounts,
    mode: usize,
) -> i64 {
    let frac = relaxed_val - relaxed_val.floor();
    let near = verify::round_f64_in_box(cbox.lower, cbox.upper, relaxed_val);
    if frac.abs() <= 1e-7 || (1.0 - frac).abs() <= 1e-7 {
        return near;
    }

    let fl = verify::round_f64_in_box(cbox.lower, cbox.upper, relaxed_val.floor());
    let ce = verify::round_f64_in_box(cbox.lower, cbox.upper, relaxed_val.ceil());
    match mode {
        0 => near,
        1 => {
            if locks.down < locks.up {
                fl
            } else if locks.up < locks.down {
                ce
            } else {
                near
            }
        }
        _ => {
            if obj_coeff > 0 {
                fl
            } else if obj_coeff < 0 {
                ce
            } else {
                near
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, space};

    use crate::kernel::model;
    use crate::{heur, policy};

    #[test]
    fn rounding_recovers_feasible_knapsack_from_fractional_lp() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (x2, 4_i64)],
            problem::scalar::LinearRange::ge(5_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 4_i64), (x1, 5_i64), (x2, 6_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let rel = space::Relaxed::new(vec![0.4, 0.7, 0.55]);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let res = super::run_rounding(
            &km,
            None,
            Some(&rel),
            &policy::LpBridgePolicy::default(),
            heur::ExecutionStage::Root,
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn rounding_advances_past_mode_zero_to_find_feasible_solution() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("both");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, -1_i64), (x1, -1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        // Both values below 0.5 cause nearest rounding in mode 0 to yield (0, 0), so mode 1/2
        // directional lock/objective rounding + repair must still recover (1, 1).
        let rel = space::Relaxed::new(vec![0.49, 0.49]);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let res = super::run_rounding(
            &km,
            None,
            Some(&rel),
            &policy::LpBridgePolicy::default(),
            heur::ExecutionStage::Root,
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }
}
