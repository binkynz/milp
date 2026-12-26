//! Exact 1-opt single-coordinate interval sweep heuristic and repair pass.
//!
//! Intersects exact row-feasible intervals along single integer coordinates in
//! strictly `O(deg(col))` metered by [`clock::DetClock`], moving each variable
//! monotonically toward zero violation and improving objective cost within its
//! active feasible interval.

use std::sync::Arc;

use milp_core::{clock, problem, space, util};
use milp_model::kernel::{model, structure, trail};
use milp_model::policy;

use crate as heur;
use crate::verify::completion_stage::{
    CompletionTarget, RuleOutcome, prepare_completion_context, setup, skeleton,
};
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

        let min_rhs = r_lo.map(|lo| lo.saturating_sub(residual));
        let max_rhs = r_hi.map(|hi| hi.saturating_sub(residual));
        let (lo_rhs, hi_rhs) = if a > 0 {
            (min_rhs, max_rhs)
        } else {
            (max_rhs, min_rhs)
        };
        // Division only overflows to `2^127`: no value reaches that lower bound, and as an upper
        // bound it excludes nothing.
        let var_lo = lo_rhs.map_or(Some(lo_128), |rhs| util::ceil_div_i128(rhs, a))?;
        let var_hi = hi_rhs
            .and_then(|rhs| util::floor_div_i128(rhs, a))
            .unwrap_or(hi_128);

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

/// Builds the rows at `vals`, widened by the boxes of the continuous columns, and sweeps the point
/// inside `boxes` when some row fails. `None` when `frame` expires before the rows are built.
pub(crate) fn sweep_widened(
    km: &model::Model,
    boxes: &[trail::ColBox],
    vals: &mut [i64],
    obj_coeffs: &[i64],
    max_passes: usize,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<row_eval::IncrementalRows> {
    let mut inc = row_eval::IncrementalRows::from_model_widened_continuous(km, vals, frame)?;
    if !inc.is_all_satisfied() {
        let _ = sweep_in_place(km, boxes, vals, &mut inc, obj_coeffs, max_passes, frame);
    }

    Some(inc)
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
        util::sat_u64(km.num_linear().div_ceil(8).max(1)),
    );

    for _pass in 0..max_passes.max(1) {
        let mut improved = false;
        for (spec, cbox) in km.columns().iter().zip(boxes) {
            if frame.is_expired() {
                return inc.is_all_satisfied();
            }
            if spec.integrality != problem::column::Integrality::Integer {
                continue;
            }
            let col = spec.id.slot();
            let cur_v = vals.get(col).copied().unwrap_or(0);
            let logic_touches = km
                .col_cardinality_slots(spec.id)
                .len()
                .saturating_add(km.col_indicator_payload_entries(spec.id).len())
                .saturating_add(km.literal_indicator_slots(spec.id).len());
            if logic_touches > 0 {
                frame.record(clock::CounterFamily::Polish, util::sat_u64(logic_touches));
            }
            let next = interval_move(km, spec, cbox, cur_v, inc, obj_coeffs, frame)
                .or_else(|| best_step(km, col, cbox, cur_v, inc, obj_coeffs));
            if let Some(next_v) = next {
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

/// The cheapest value that satisfies every linear row of `spec`, or the closest one for a column
/// without a cost. `None` when that is no move or adds violation.
fn interval_move(
    km: &model::Model,
    spec: &model::ColumnSpec,
    cbox: &trail::ColBox,
    cur_v: i64,
    inc: &row_eval::IncrementalRows,
    obj_coeffs: &[i64],
    frame: &mut clock::ClockFrame<'_>,
) -> Option<i64> {
    let (box_lo, box_hi) = verify::box_bounds_i64(cbox);
    let (lo, hi) = feasible_linear_interval_for_spec(km, spec, cur_v, box_lo, box_hi, inc, frame)?;
    let col = spec.id.slot();
    let cost = obj_coeffs.get(col).copied().unwrap_or(0);
    let target = if cost > 0 {
        lo
    } else if cost < 0 {
        hi
    } else if lo <= cur_v && cur_v <= hi {
        cur_v
    } else if cur_v < lo {
        lo
    } else {
        hi
    };

    (target != cur_v && inc.delta_weighted_violation(km, col, cur_v, target, &[]) <= 0)
        .then_some(target)
}

/// The step to a bound or a neighbor that removes the most violation, or that lowers the cost once
/// every row holds.
fn best_step(
    km: &model::Model,
    col: usize,
    cbox: &trail::ColBox,
    cur_v: i64,
    inc: &row_eval::IncrementalRows,
    obj_coeffs: &[i64],
) -> Option<i64> {
    let (box_lo, box_hi) = verify::box_bounds_i64(cbox);
    let steps = [
        box_lo,
        box_hi,
        cur_v.saturating_sub(1),
        cur_v.saturating_add(1),
    ]
    .map(|step| verify::clamp_i64_to_box(cbox.lower, cbox.upper, step));
    let mut best: Option<((i128, i128), i64)> = None;
    for (idx, &step) in steps.iter().enumerate() {
        if step == cur_v || steps.get(..idx).is_some_and(|s| s.contains(&step)) {
            continue;
        }
        let violation = inc.delta_weighted_violation(km, col, cur_v, step, &[]);
        let cost = row_eval::IncrementalRows::delta_objective(obj_coeffs, col, cur_v, step);
        let improves = violation < 0 || (violation == 0 && inc.is_all_satisfied() && cost < 0);
        let score = (-violation, -cost);
        if improves && best.is_none_or(|(top, _)| score > top) {
            best = Some((score, step));
        }
    }

    best.map(|(_, step)| step)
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
    let target = CompletionTarget::new(
        heur::CandidateSource::Rounding,
        Some(heur::RuleFamily::IntervalSweep),
        false,
        opts.active_slot,
    );
    let Some(Some(ready)) =
        prepare_completion_context(km, st_opt, target, cancel, clock).into_partial()
    else {
        return Ok(None);
    };
    let obj_coeffs = verify::objective_coeffs_i64_at(km, opts.active_slot);
    let relaxed = verify::relaxation_values(km, relaxation);
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, opts.active_slot)
            .saturating_add(util::sat_u64(ready.ncols))
            .div_ceil(8)
            .max(1),
    );
    let fresh;
    let root_trail = if let Some(snap) = opts
        .root_prop
        .filter(|snap| snap.matches(km, opts.active_slot))
    {
        snap.trail()
    } else {
        let request = setup::BaseRequest {
            km,
            st: &ready.st,
            shared_model: opts.shared_model,
            root_prop: None,
            local_boxes: None,
            active_slot: opts.active_slot,
            built_trail: None,
            first_run: setup::FirstRun::ToFrameEnd,
        };
        let setup::BaseState::Ready(base) = setup::base_propagation(request, clock)? else {
            return Ok(None);
        };
        fresh = base.trail;
        &fresh
    };
    let seeds = SweepSeeds {
        km,
        st: &ready.st,
        root_trail,
        relaxed: &relaxed,
        obj_coeffs: &obj_coeffs,
    };

    let mut best: Option<heur::PrimalCandidate> = None;
    for seed_idx in 0..DEFAULT_MAX_SEEDS {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let Some(swept) = seeds.sweep(seed_idx, clock) else {
            break;
        };
        if let Some(cand) = complete_swept(km, &swept, lp_policy, target, cancel, clock)?
            && best
                .as_ref()
                .is_none_or(|prev| cand.objective < prev.objective)
        {
            best = Some(cand);
        }
    }

    Ok(best)
}

/// Starting points of the sweep inside the propagated root boxes.
struct SweepSeeds<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    root_trail: &'a trail::Trail,
    relaxed: &'a [f64],
    obj_coeffs: &'a [i64],
}

/// A swept point.
struct Swept {
    vals: Vec<i64>,
    /// Whether every row holds, with continuous columns widened to their boxes.
    holds: bool,
    /// Whether the sweep spent its frame.
    expired: bool,
}

impl SweepSeeds<'_> {
    /// Sweeps the point of `seed_idx`. `None` when the frame expires before its rows are built.
    fn sweep(&self, seed_idx: usize, clock: &mut clock::DetClock) -> Option<Swept> {
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        let mut vals = self.values(seed_idx, &mut frame);
        let mut inc =
            row_eval::IncrementalRows::from_model_widened_continuous(self.km, &vals, &mut frame)?;
        let holds = sweep_in_place(
            self.km,
            self.root_trail.boxes(),
            &mut vals,
            &mut inc,
            self.obj_coeffs,
            DEFAULT_MAX_PASSES,
            &mut frame,
        );

        Some(Swept {
            vals,
            holds,
            expired: frame.is_expired(),
        })
    }

    /// Seed 0 rounds the relaxation, seed 1 follows costs and locks, and the last one stays as
    /// close to zero as the boxes allow.
    fn values(&self, seed_idx: usize, frame: &mut clock::ClockFrame<'_>) -> Vec<i64> {
        frame.record(
            clock::CounterFamily::Scan,
            util::sat_u64(self.km.num_cols().div_ceil(16).max(1)),
        );
        let mut vals = vec![0_i64; self.km.num_cols()];
        if frame.is_expired() {
            return vals;
        }
        for (c, (spec, val)) in self.km.columns().iter().zip(&mut vals).enumerate() {
            let cbox = self.root_trail.box_of(spec.id).unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
            *val = match seed_idx {
                0 => verify::round_f64_in_box(
                    cbox.lower,
                    cbox.upper,
                    self.relaxed.get(c).copied().unwrap_or(0.0),
                ),
                1 => verify::initial_integer_seed_in_box(
                    &cbox,
                    self.obj_coeffs.get(c).copied().unwrap_or(0),
                    self.st.locks.get(spec.id),
                ),
                _ => verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0),
            };
        }

        vals
    }
}

/// Completes a mixed point whose sweep finished, or certifies a pure-integer one whose rows hold.
fn complete_swept(
    km: &model::Model,
    swept: &Swept,
    lp_policy: &policy::LpBridgePolicy,
    target: CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if verify::has_continuous_columns(km) {
        if swept.expired {
            return Ok(None);
        }
        return verify::complete_and_verify_target(
            km,
            &swept.vals,
            lp_policy,
            target,
            cancel,
            clock,
        );
    }
    if !swept.holds {
        return Ok(None);
    }

    // Starts no LP, so the point is certified even when its sweep spent the frame.
    let outcome =
        skeleton::complete_or_defer_i64(km, &swept.vals, lp_policy, target, cancel, clock)?;
    Ok(match outcome {
        RuleOutcome::Candidate(cand) => Some(cand),
        RuleOutcome::PendingSkeletons(_) | RuleOutcome::None => None,
    })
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
