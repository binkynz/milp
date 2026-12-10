//! Multi-order lock-, degree-, and objective-guided constraint propagation fixing.
//!
//! Sequentially fixes integer columns along multiple deterministic lock and
//! degree priority orders with domain propagation and single-level backtracking,
//! repairing residual violations via [`interval_sweep::sweep_in_place`] and
//! exact continuous completion.

use std::sync::Arc;

use milp_core::{clock, domain, problem};

use crate::heur::{interval_sweep, row_eval, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::{heur, policy};

/// Result returned by [`run_lock_fixing`] providing either a verified complete
/// incumbent or the best repaired integer coordinate seed for downstream
/// local search.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum LockFixingOutcome {
    /// Verified primal candidate accepted by exact model checkers.
    Candidate(heur::PrimalCandidate),
    /// Best partial integer assignment vector (containing fewer residual
    /// violations than initial seeds) ready for downstream repair.
    Partial(Vec<i64>),
    /// Heuristic aborted on budget, conflict, or cancellation with no seed.
    Unsolved,
}

#[derive(Clone, Copy, Debug)]
enum FixingOrder {
    MinTotalLocks,
    MaxLockImbalance,
    DegreeFirst,
    ObjectiveWeighted,
}

const FIXING_ORDERS: [FixingOrder; 4] = [
    FixingOrder::MinTotalLocks,
    FixingOrder::MaxLockImbalance,
    FixingOrder::DegreeFirst,
    FixingOrder::ObjectiveWeighted,
];

/// Runs multi-order lock/degree propagation fixing strictly within `clock`'s
/// active frame budget.
pub fn run_lock_fixing(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<LockFixingOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(LockFixingOutcome::Unsolved);
    }

    let slot = heur::ledger::RuleFamily::LockFixing.slot();
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(LockFixingOutcome::Unsolved);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(LockFixingOutcome::Unsolved);
    }

    let obj_coeffs = verify::objective_coeffs_i64(km);
    let km_arc = Arc::new(km.clone());
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    let mut base_trail = trail::Trail::from_model(km);
    let level_id = km
        .levels()
        .first()
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let init_prop_cap = u64::try_from(ncols.clamp(512, 4_096))
        .unwrap_or(512)
        .saturating_mul(2_048);
    let initial_prop_ok = {
        let mut pframe = clock.push_frame_sub_ticks(init_prop_cap.max(1));
        let out = prop.propagate(&mut base_trail, st, level_id, None, pframe.clock_mut());
        let _ = pframe.finish();
        match out {
            propagation::PropagateOutcome::Consistent { .. } => true,
            propagation::PropagateOutcome::BudgetExpired { .. } => {
                base_trail = trail::Trail::from_model(km);
                false
            }
            propagation::PropagateOutcome::Conflict { .. } => {
                return Ok(LockFixingOutcome::Unsolved);
            }
        }
    };

    let mut best_cand: Option<heur::PrimalCandidate> = None;
    let mut best_partial: Option<(usize, Vec<i64>)> = None;

    for order in FIXING_ORDERS {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }

        let mut ranked: Vec<(u64, usize)> = km
            .columns()
            .iter()
            .enumerate()
            .filter(|(_, spec)| spec.integrality == problem::column::Integrality::Integer)
            .map(|(c, spec)| {
                let locks = st.locks.get(spec.id);
                let deg = km.col_linear_entries(spec.id).len();
                let abs_c = obj_coeffs.get(c).copied().unwrap_or(0).unsigned_abs();
                let key = match order {
                    FixingOrder::MinTotalLocks => {
                        u64::from(locks.down).saturating_add(u64::from(locks.up))
                    }
                    FixingOrder::MaxLockImbalance => {
                        u64::from(u32::MAX - locks.up.abs_diff(locks.down))
                    }
                    FixingOrder::DegreeFirst => u64::try_from(usize::MAX - deg).unwrap_or(u64::MAX),
                    FixingOrder::ObjectiveWeighted => u64::MAX.saturating_sub(abs_c),
                };
                (key, c)
            })
            .collect();
        ranked.sort_unstable();

        let mut cur_trail = base_trail.clone();
        prop.sync_from_trail(&cur_trail);
        let mut aborted = false;
        let prop_budget_sub_ticks = u64::try_from(ranked.len().clamp(512, 4_096))
            .unwrap_or(512)
            .saturating_mul(1_024);
        let mut prop_spent_sub_ticks = 0_u64;
        let mut prop_active = initial_prop_ok;
        clock.record(
            clock::CounterFamily::Polish,
            u64::try_from(ranked.len().div_ceil(16).max(1)).unwrap_or(1),
        );

        for &(_, col) in &ranked {
            if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                aborted = true;
                break;
            }

            let Some(spec) = km.columns().get(col) else {
                continue;
            };
            let Some(cbox) = cur_trail.box_of(spec.id) else {
                continue;
            };
            let (lo, hi) = verify::box_bounds_i64(&cbox);
            if lo >= hi {
                continue;
            }
            if !prop_active || prop_spent_sub_ticks >= prop_budget_sub_ticks {
                continue;
            }

            let locks = st.locks.get(spec.id);
            let obj_c = obj_coeffs.get(col).copied().unwrap_or(0);
            let prefer_upper = if locks.up < locks.down {
                true
            } else if locks.down < locks.up {
                false
            } else {
                obj_c < 0
            };
            let (first_side, first_val, alt_side, alt_val) = if prefer_upper {
                (domain::Side::Lower, hi, domain::Side::Upper, lo)
            } else {
                (domain::Side::Upper, lo, domain::Side::Lower, hi)
            };

            let mut fixed_ok = false;
            for (side, val) in [(first_side, first_val), (alt_side, alt_val)] {
                let mark = cur_trail.mark();
                let lit = trail::Literal {
                    column: spec.id,
                    side,
                    value: val,
                };
                if cur_trail.push_decision(lit) != Ok(trail::TightenOutcome::Conflict) {
                    let rem_prop = prop_budget_sub_ticks.saturating_sub(prop_spent_sub_ticks);
                    let mut pframe = clock.push_frame_sub_ticks(rem_prop.max(1));
                    let prop_out =
                        prop.propagate(&mut cur_trail, st, level_id, None, pframe.clock_mut());
                    prop_spent_sub_ticks = prop_spent_sub_ticks.saturating_add(pframe.finish());
                    match prop_out {
                        propagation::PropagateOutcome::Consistent { .. } => {
                            fixed_ok = true;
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
                            fixed_ok = true;
                            break;
                        }
                    }
                } else {
                    cur_trail.rollback_to(mark);
                }
            }

            if aborted || !fixed_ok {
                break;
            }
        }

        if aborted {
            continue;
        }

        let mut vals = vec![0_i64; ncols];
        for (c, spec) in km.columns().iter().enumerate() {
            let Some(cbox) = cur_trail.box_of(spec.id) else {
                continue;
            };
            let obj_c = obj_coeffs.get(c).copied().unwrap_or(0);
            if let Some(target) = vals.get_mut(c) {
                *target = verify::initial_integer_seed_in_box(&cbox, obj_c, st.locks.get(spec.id));
            }
        }

        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        if let Some(mut inc) =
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
            let viol = inc.total_violated();
            let _ = frame.finish();

            if viol > 0 && best_partial.as_ref().is_none_or(|(bv, _)| viol < *bv) {
                best_partial = Some((viol, vals.clone()));
            }
        } else {
            let _ = frame.finish();
        }

        if let Some(cand) = verify::complete_and_verify_i64(
            km,
            &vals,
            lp_policy,
            heur::CandidateSource::Rounding,
            slot,
            cancel,
            clock,
        )? {
            let better = best_cand
                .as_ref()
                .is_none_or(|prev| cand.objective < prev.objective);
            if better {
                best_cand = Some(cand);
            }
        }
    }

    if let Some(cand) = best_cand {
        return Ok(LockFixingOutcome::Candidate(cand));
    }
    if let Some((_, partial)) = best_partial {
        return Ok(LockFixingOutcome::Partial(partial));
    }

    Ok(LockFixingOutcome::Unsolved)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};

    use crate::kernel::model;
    use crate::policy;

    #[test]
    fn lock_fixing_finds_feasible_multi_constraint_assignment() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");

        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_linear(
            [(x1, 1_i64), (x2, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("c1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 5_i64), (x1, 3_i64), (x2, 2_i64), (x3, 4_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let out = super::run_lock_fixing(
            &km,
            None,
            &policy::LpBridgePolicy::default(),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(matches!(out, super::LockFixingOutcome::Candidate(_)));
    }
}
