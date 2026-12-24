//! Exact 1-opt single-coordinate interval sweep heuristic and repair pass.
//!
//! Intersects exact row-feasible intervals along single integer coordinates in
//! strictly `O(deg(col))` metered by [`clock::DetClock`], moving each variable
//! monotonically toward zero violation and improving objective cost within its
//! active feasible interval.

use std::sync::Arc;

use milp_core::{clock, problem, space, util};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::policy;

use crate as heur;
use crate::{row_eval, verify};

const DEFAULT_MAX_PASSES: usize = 4;
const DEFAULT_MAX_SEEDS: usize = 3;

/// Computes the intersection of feasible integer intervals `[l, u]` across all
/// linear rows incident to integer column `col`, returning `Some((lo, hi))`
/// when `vals[col]` can satisfy all linear rows simultaneously, or `None` if no
/// single value makes all incident linear rows feasible.
#[must_use]
pub fn feasible_linear_interval_for_col(
    km: &model::Model,
    col: usize,
    cur_val: i64,
    cbox: &trail::ColBox,
    inc: &row_eval::IncrementalRows,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<(i64, i64)> {
    let spec = km.columns().get(col)?;
    let (lo, hi) = verify::box_bounds_i64(cbox);

    feasible_linear_interval_for_spec(km, spec, cur_val, lo, hi, inc, frame)
}

fn feasible_linear_interval_for_spec(
    km: &model::Model,
    spec: &model::ColumnSpec,
    cur_val: i64,
    lo: i64,
    hi: i64,
    inc: &row_eval::IncrementalRows,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<(i64, i64)> {
    let mut lo_128 = i128::from(lo);
    let mut hi_128 = i128::from(hi);
    let cur_128 = i128::from(cur_val);
    let filter_active = inc.mode() == row_eval::RowFilterMode::PureIntegerRows;
    let active_linear = inc.linear.active.as_slice();
    let overflowed = inc.linear.overflowed.as_slice();
    let acts = inc.linear.acts.as_slice();
    let ranges = inc.linear.ranges.as_slice();

    for entry in km.col_linear_entries(spec.id) {
        if frame.is_expired() {
            return None;
        }
        frame.record(clock::CounterFamily::Polish, 1);
        let r = entry.row_slot;
        if filter_active && !active_linear.get(r).copied().unwrap_or(false) {
            continue;
        }
        if overflowed.get(r).copied().unwrap_or(true) {
            continue;
        }
        let Some(&act) = acts.get(r) else {
            continue;
        };
        let a = i128::from(entry.coeff);
        if a == 0 {
            continue;
        }
        let residual = act.saturating_sub(a.saturating_mul(cur_128));
        let (r_lo, r_hi) = ranges.get(r).copied().unwrap_or((None, None));

        let (var_lo, var_hi) = match (r_lo, r_hi) {
            (Some(rl), Some(rh)) => {
                let lhs_min = rl.saturating_sub(residual);
                let lhs_max = rh.saturating_sub(residual);
                divide_interval(a, lhs_min, lhs_max)
            }
            (Some(rl), None) => {
                let lhs_min = rl.saturating_sub(residual);
                if a > 0 {
                    (ceil_div_i128(lhs_min, a), hi_128)
                } else {
                    (lo_128, floor_div_i128(lhs_min, a))
                }
            }
            (None, Some(rh)) => {
                let lhs_max = rh.saturating_sub(residual);
                if a > 0 {
                    (lo_128, floor_div_i128(lhs_max, a))
                } else {
                    (ceil_div_i128(lhs_max, a), hi_128)
                }
            }
            (None, None) => (lo_128, hi_128),
        };

        if var_lo > hi_128 || var_hi < lo_128 {
            return None;
        }
        if var_lo > lo_128 {
            lo_128 = var_lo;
        }
        if var_hi < hi_128 {
            hi_128 = var_hi;
        }
        if lo_128 > hi_128 {
            return None;
        }
    }

    Some((i64::try_from(lo_128).ok()?, i64::try_from(hi_128).ok()?))
}

fn divide_interval(a: i128, min_rhs: i128, max_rhs: i128) -> (i128, i128) {
    if a > 0 {
        (ceil_div_i128(min_rhs, a), floor_div_i128(max_rhs, a))
    } else {
        (ceil_div_i128(max_rhs, a), floor_div_i128(min_rhs, a))
    }
}

#[inline]
fn floor_div_i128(num: i128, den: i128) -> i128 {
    // Callers enforce `den != 0`; the sole `None` is `i128::MIN / -1 = +2^127 > i64::MAX`.
    util::floor_div_i128(num, den).unwrap_or(i128::MAX)
}

#[inline]
fn ceil_div_i128(num: i128, den: i128) -> i128 {
    // Callers enforce `den != 0`; the sole `None` is `i128::MIN / -1 = +2^127 > i64::MAX`.
    util::ceil_div_i128(num, den).unwrap_or(i128::MAX)
}

/// Repairs and polishes `vals` in place within `boxes` across up to
/// `max_passes` coordinate sweeps metered onto `frame`, returning `true` if
/// all integer-trackable constraints are satisfied at termination.
pub fn sweep_in_place(
    km: &model::Model,
    boxes: &[trail::ColBox],
    vals: &mut [i64],
    inc: &mut row_eval::IncrementalRows,
    obj_coeffs: &[i64],
    max_passes: usize,
    frame: &mut clock::ClockFrame<'_>,
) -> bool {
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_linear().div_ceil(8).max(1)).unwrap_or(1),
    );
    let has_cards = km.num_cardinalities() > 0;
    let has_inds = km.num_indicators() > 0;

    for _pass in 0..max_passes.max(1) {
        if frame.is_expired() {
            return inc.is_all_satisfied();
        }
        let mut improved = false;

        for (col, spec) in km.columns().iter().enumerate() {
            if frame.is_expired() {
                return inc.is_all_satisfied();
            }
            if spec.integrality != problem::column::Integrality::Integer {
                continue;
            }
            let Some(cbox) = boxes.get(col) else {
                continue;
            };
            let cur_v = vals.get(col).copied().unwrap_or(0);
            let obj_c = obj_coeffs.get(col).copied().unwrap_or(0);

            if has_cards || has_inds {
                let extra_touches = (if has_cards {
                    km.col_cardinality_slots(spec.id).len()
                } else {
                    0
                })
                .saturating_add(if has_inds {
                    km.col_indicator_payload_entries(spec.id)
                        .len()
                        .saturating_add(km.literal_indicator_slots(spec.id).len())
                } else {
                    0
                });
                if extra_touches > 0 {
                    frame.record(
                        clock::CounterFamily::Polish,
                        u64::try_from(extra_touches).unwrap_or(1),
                    );
                }
            }
            let (blo, bhi) = verify::box_bounds_i64(cbox);
            if let Some((ilo, ihi)) =
                feasible_linear_interval_for_spec(km, spec, cur_v, blo, bhi, inc, frame)
            {
                let target = if obj_c > 0 {
                    ilo
                } else if obj_c < 0 {
                    ihi
                } else if ilo <= cur_v && cur_v <= ihi {
                    cur_v
                } else if cur_v < ilo {
                    ilo
                } else {
                    ihi
                };
                if target != cur_v {
                    let net_v = inc.delta_weighted_violation(km, col, cur_v, target, &[]);
                    if net_v <= 0 {
                        if let Some(slot) = vals.get_mut(col) {
                            *slot = target;
                        }
                        inc.update_column(km, col, cur_v, target, vals, frame);
                        improved = true;
                        continue;
                    }
                }
            }

            let step_cands = [blo, bhi, cur_v.saturating_sub(1), cur_v.saturating_add(1)];
            let mut seen = [0_i64; 4];
            let mut seen_len = 0_usize;
            let mut best_cand: Option<(i128, i128, i64)> = None;
            for cand in step_cands {
                let clamped = verify::clamp_i64_to_box(cbox.lower, cbox.upper, cand);
                if clamped == cur_v || seen.get(..seen_len).is_some_and(|s| s.contains(&clamped)) {
                    continue;
                }
                if let Some(slot) = seen.get_mut(seen_len) {
                    *slot = clamped;
                    seen_len = seen_len.saturating_add(1);
                }
                let dv = inc.delta_weighted_violation(km, col, cur_v, clamped, &[]);
                let do_cost =
                    row_eval::IncrementalRows::delta_objective(obj_coeffs, col, cur_v, clamped);
                if dv < 0 || (dv == 0 && inc.total_violated() == 0 && do_cost < 0) {
                    let score = (-dv, -do_cost);
                    if best_cand.is_none_or(|(bv, bo, _)| score > (bv, bo)) {
                        best_cand = Some((score.0, score.1, clamped));
                    }
                }
            }
            if let Some((_, _, next_v)) = best_cand {
                if let Some(slot) = vals.get_mut(col) {
                    *slot = next_v;
                }
                inc.update_column(km, col, cur_v, next_v, vals, frame);
                improved = true;
            }
        }

        if !improved {
            break;
        }
    }

    inc.is_all_satisfied()
}

pub(crate) struct IntervalSweepSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) active_slot: usize,
}

pub(crate) fn run_interval_sweep_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    opts: IntervalSweepSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(None);
    }
    let rule = Some(heur::RuleFamily::IntervalSweep);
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

    let obj_coeffs = verify::objective_coeffs_i64_at(km, opts.active_slot);
    let relaxed = verify::relaxation_values(km, relaxation);
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, opts.active_slot)
            .saturating_add(util::sat_u64(ncols))
            .div_ceil(8)
            .max(1),
    );
    let owned_trail: trail::Trail;
    let base_trail: &trail::Trail = if let Some(snap) =
        opts.root_prop.filter(|s| s.matches(km, opts.active_slot))
    {
        snap.trail()
    } else {
        if !verify::completion_stage::setup::setup_fits_frame(
            clock,
            verify::completion_stage::setup::propagation_setup_ops(km, opts.shared_model, None),
        ) {
            return Ok(None);
        }
        let km_arc =
            verify::completion_stage::setup::shared_or_cloned_model(km, opts.shared_model, clock);
        let mut prop = propagation::Propagation::new(km_arc);
        clock.record(clock::CounterFamily::Scan, prop.setup_ops());
        let mut fresh_trail = trail::Trail::from_model(km);
        clock.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, None),
        );
        let level_id = km
            .levels()
            .get(opts.active_slot)
            .map_or(problem::objective::LevelId::new(0), |l| l.id);

        match prop.propagate(&mut fresh_trail, st, level_id, None, clock) {
            propagation::PropagateOutcome::Consistent { .. } => {}
            propagation::PropagateOutcome::Conflict { .. }
            | propagation::PropagateOutcome::BudgetExpired { .. } => return Ok(None),
            propagation::PropagateOutcome::Invariant(err) => return Err(err.into()),
        }
        owned_trail = fresh_trail;
        &owned_trail
    };

    let mut best: Option<heur::PrimalCandidate> = None;

    for seed_idx in 0..DEFAULT_MAX_SEEDS {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
        );
        let mut vals = vec![0_i64; ncols];

        for (c, spec) in km.columns().iter().enumerate() {
            if frame.is_expired() {
                break;
            }
            let cbox = base_trail.box_of(spec.id).unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
            let init_v = match seed_idx {
                0 => verify::round_f64_in_box(
                    cbox.lower,
                    cbox.upper,
                    relaxed.get(c).copied().unwrap_or(0.0),
                ),
                1 => verify::initial_integer_seed_in_box(
                    &cbox,
                    obj_coeffs.get(c).copied().unwrap_or(0),
                    st.locks.get(spec.id),
                ),
                _ => verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0),
            };
            if let Some(target) = vals.get_mut(c) {
                *target = init_v;
            }
        }

        let Some(mut inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(km, &vals, &mut frame)
        else {
            let _ = frame.finish();
            break;
        };

        let ok = sweep_in_place(
            km,
            base_trail.boxes(),
            &mut vals,
            &mut inc,
            &obj_coeffs,
            DEFAULT_MAX_PASSES,
            &mut frame,
        );
        let expired = frame.is_expired();
        let _ = frame.finish();

        let target = verify::completion_stage::CompletionTarget::new(
            heur::CandidateSource::Rounding,
            rule,
            false,
            opts.active_slot,
        );
        let found = if verify::has_continuous_columns(km) {
            if expired {
                continue;
            }
            verify::complete_and_verify_target(km, &vals, lp_policy, target, cancel, clock)?
        } else if ok {
            // Starts no LP, so the point is certified even when its sweep spent the frame.
            match verify::completion_stage::skeleton::complete_or_defer_i64(
                km, &vals, lp_policy, target, cancel, clock,
            )? {
                verify::completion_stage::RuleOutcome::Candidate(cand) => Some(cand),
                verify::completion_stage::RuleOutcome::PendingSkeletons(_)
                | verify::completion_stage::RuleOutcome::None => None,
            }
        } else {
            continue;
        };
        if let Some(cand) = found {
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

#[cfg(test)]
mod tests {
    fn run_interval_sweep(
        km: &milp_model::kernel::model::Model,
        st_opt: Option<&milp_model::kernel::structure::Structure>,
        relaxation: Option<&milp_core::space::Relaxed>,
        lp_policy: &milp_model::policy::LpBridgePolicy,
        cancel: Option<&milp_core::clock::CancelToken>,
        clock: &mut milp_core::clock::DetClock,
    ) -> Result<Option<crate::PrimalCandidate>, crate::HeurError> {
        super::run_interval_sweep_in_suite(
            km,
            st_opt,
            relaxation,
            lp_policy,
            super::IntervalSweepSuiteOpts {
                shared_model: None,
                root_prop: None,
                active_slot: 0,
            },
            cancel,
            clock,
        )
    }
    use milp_core::{clock, problem};
    use milp_model::kernel::model;
    use milp_model::policy;

    use crate::verify;

    #[test]
    fn interval_sweep_certifies_a_pure_integer_repair_that_spent_the_frame() {
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..6).map(|_| b.add_binary().expect("x")).collect();
        for (tag, pair) in cols.windows(2).enumerate() {
            b.add_linear(
                pair.iter().map(|&c| (c, 1_i64)),
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(tag).expect("tag"),
                )),
            )
            .expect("cover");
        }
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let lp_policy = policy::LpBridgePolicy::default();
        let new_clock =
            || clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        // Exact certification alone, on an unlimited clock.
        let mut alone = new_clock();
        let target = verify::completion_stage::CompletionTarget::new(
            crate::CandidateSource::Rounding,
            None,
            false,
            0,
        );
        let certified = verify::completion_stage::skeleton::complete_or_defer_i64(
            &km, &[1; 6], &lp_policy, target, None, &mut alone,
        )
        .expect("certify");
        assert!(matches!(
            certified,
            verify::completion_stage::RuleOutcome::Candidate(_)
        ));

        let step = clock::FamilyWeights::default().charge_for(clock::CounterFamily::Polish, 1);
        let (cap, spent) = (1..100_000_u64)
            .find_map(|k| {
                let cap = k.saturating_mul(step);
                let mut clk = new_clock();
                let mut frame = clk.push_frame_sub_ticks(cap);
                let found =
                    run_interval_sweep(&km, None, None, &lp_policy, None, frame.clock_mut())
                        .expect("sweep ok");
                let spent = frame.finish();
                found.map(|_| (cap, spent))
            })
            .expect("a large enough frame repairs a seed");
        assert!(
            spent.saturating_sub(cap) >= alone.spent_sub_ticks(),
            "the smallest frame that yields a point expires before certification: \
             spent {spent} of {cap}"
        );
    }

    #[test]
    fn interval_sweep_repairs_general_integer_packing_constraints() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let x2 = b.add_integer(0, 10).expect("x2");

        b.add_linear(
            [(x0, 2_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(8_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_linear(
            [(x1, 1_i64), (x2, 3_i64)],
            problem::scalar::LinearRange::ge(9_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("c1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 3_i64), (x1, 2_i64), (x2, 5_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let res = run_interval_sweep(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn floor_and_ceil_div_i128_satisfy_rational_inequalities_for_both_signs() {
        let nums = [
            0_i128,
            1,
            -1,
            5,
            -5,
            6,
            -6,
            7,
            -7,
            i128::from(i64::MIN),
            i128::from(i64::MIN) + 1,
            i128::from(i64::MAX),
            i128::from(i64::MIN) - 3,
            i128::from(i64::MAX) + 3,
        ];
        let dens = [
            1_i128,
            -1,
            2,
            -2,
            3,
            -3,
            5,
            -5,
            i128::from(i64::MAX),
            i128::from(i64::MIN),
            i128::from(i64::MAX) + 7,
            i128::from(i64::MIN) - 7,
        ];
        for &n in &nums {
            for &d in &dens {
                let fl = super::floor_div_i128(n, d);
                let cl = super::ceil_div_i128(n, d);
                let fl_d = fl.checked_mul(d).expect("fl*d fits");
                let cl_d = cl.checked_mul(d).expect("cl*d fits");
                if d > 0 {
                    assert!(fl_d <= n && n < fl_d + d, "floor {n}/{d} -> {fl}");
                    assert!(cl_d - d < n && n <= cl_d, "ceil {n}/{d} -> {cl}");
                } else {
                    assert!(fl_d >= n && n > fl_d + d, "floor {n}/{d} -> {fl}");
                    assert!(cl_d - d > n && n >= cl_d, "ceil {n}/{d} -> {cl}");
                }
            }
        }
        assert_eq!(super::floor_div_i128(i128::MIN, -1), i128::MAX);
        assert_eq!(super::ceil_div_i128(i128::MIN, -1), i128::MAX);
    }

    #[test]
    fn feasible_linear_interval_tightens_negative_coefficients_exactly() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(-10, 10).expect("x");
        // -2x >= 5  ==>  x <= -3
        b.add_linear(
            [(x, -2_i64)],
            problem::scalar::LinearRange::ge(5_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("ge");
        // -2x <= 11  ==>  x >= -5
        b.add_linear(
            [(x, -2_i64)],
            problem::scalar::LinearRange::le(11_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("le");
        // -5 <= -2x <= 9  ==>  -4 <= x <= 2
        b.add_linear(
            [(x, -2_i64)],
            problem::scalar::LinearRange::between(-5_i64, 9_i64).expect("between"),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("rng");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let vals = [0_i64];
        let spec = km.columns().first().expect("col 0");
        let cbox = milp_model::kernel::trail::ColBox {
            lower: spec.lower,
            upper: spec.upper,
            integrality: spec.integrality,
        };
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(10_000));
        let inc =
            crate::row_eval::IncrementalRows::from_model_widened_continuous(&km, &vals, &mut frame)
                .expect("inc");
        let interval = super::feasible_linear_interval_for_col(&km, 0, 0, &cbox, &inc, &mut frame);
        let _ = frame.finish();
        assert_eq!(interval, Some((-4, -3)));
    }
}
