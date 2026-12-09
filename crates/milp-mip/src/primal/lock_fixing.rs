//! Lock-, constraint-, and objective-guided constructive propagation fixing passes.

use std::sync::atomic::AtomicBool;

use milp_core::model::{column, level, problem};
use milp_core::space::point;
use milp_core::{clock, domain};
use milp_lp::{propagation, structure};

use crate::node::candidate;
use crate::primal::{self, interval_sweep, rounding};

/// Result of lock- and cost-guided constructive propagation ([`lock_fixing_detailed`]).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LockFixingOutcome {
    /// Complete feasible integral assignment.
    Candidate(candidate::CandidatePoint),
    /// Partial assignment when propagation stopped short of fixing every integer column.
    Partial {
        /// Lowest-violation full integer seed vector for fallback local search.
        seed: Vec<i64>,
        /// Subset of initially free integer columns that tightened to singletons on the trail.
        fixed: Vec<(column::Id, i64)>,
        /// Total initially free integer columns before fixing.
        free_integers: usize,
    },
}

/// Runs a fast LP-free lock-, constraint-, and objective-guided constructive propagation pass
/// with one-opt coordinate sweep (Berthold 2006; Gamrath et al. 2019), returning either a complete
/// feasible integral point or a partial propagated fixing set plus lowest-violation seed.
pub fn lock_fixing_detailed(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    active_level: level::Id,
    bounds: &[domain::Bounds],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> LockFixingOutcome {
    let mut base_boxes = primal::active_bounds_vec(problem, bounds);
    for (slot, (_, col_def)) in problem.columns().iter().enumerate() {
        if col_def.integrality() == column::Integrality::Integer {
            continue;
        }
        if let Some(b) = base_boxes.get_mut(slot) {
            let lo = match col_def.lower() {
                column::Side::Finite(v) => domain::Endpoint::Finite(v),
                column::Side::Free => domain::Endpoint::Free,
            };
            let hi = match col_def.upper() {
                column::Side::Finite(v) => domain::Endpoint::Finite(v),
                column::Side::Free => domain::Endpoint::Free,
            };
            if let Ok(full_b) = domain::Bounds::steered(lo, hi) {
                let eff_lo = b.lower().max(full_b.lower());
                let eff_hi = b.upper().min(full_b.upper());
                if eff_lo <= eff_hi
                    && let Ok(merged) = domain::Bounds::steered(
                        domain::Endpoint::Finite(eff_lo),
                        domain::Endpoint::Finite(eff_hi),
                    )
                {
                    *b = merged;
                }
            }
        }
    }
    let costs = primal::level_costs(problem, active_level);

    // Check trivial box-corner seeds and exact 1-opt coordinate interval sweep first before heavy
    // propagation dives exhaust large-model frames.
    let (box_viols, box_seed) =
        rounding::best_box_seed_with_viols(problem, structure_store, active_level, &base_boxes);
    if box_viols == 0 {
        return LockFixingOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
            point::Point::new(box_seed),
        ));
    }
    let nnz: u64 = problem
        .rows()
        .iter()
        .map(|(_, r)| u64::try_from(r.terms().len()).unwrap_or(0))
        .sum::<u64>()
        .max(1);
    let sweep_cap = nnz
        .saturating_mul(16)
        .saturating_mul(32)
        .div_ceil(1_024)
        .clamp(
            primal::LOCK_FIXING_WORK_FLOOR,
            primal::LOCK_FIXING_SWEEP_CAP,
        );
    let mut sweep_vals: Vec<i64> = base_boxes
        .iter()
        .map(|b| 0_i64.clamp(b.lower(), b.upper()))
        .collect();
    let sweep_hit = if !frame.is_expired() && !clock::CancelToken::flag_cancelled(cancel) {
        let mut sweep_frame = frame.clock_mut().push_frame(sweep_cap);
        interval_sweep::exact_interval_sweep(
            problem,
            &base_boxes,
            &mut sweep_vals,
            &mut sweep_frame,
            cancel,
        )
    } else {
        false
    };
    if sweep_hit {
        return LockFixingOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
            point::Point::new(sweep_vals),
        ));
    }
    let mut free_cols: Vec<column::Id> = Vec::new();
    let mut lock_ordered: Vec<(u64, column::Id)> = Vec::new();
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(b) = base_boxes.get(col_id.slot()).copied() else {
            continue;
        };
        if b.is_fixed() {
            continue;
        }
        free_cols.push(col_id);
        let lc = structure_store.locks.counts(col_id, active_level, None);
        let total_locks = u64::from(lc.down).saturating_add(u64::from(lc.up));
        let score = total_locks
            .saturating_mul(4)
            .saturating_add(u64::from(lc.down.abs_diff(lc.up)));
        lock_ordered.push((score, col_id));
    }
    let free_integers = free_cols.len();
    lock_ordered.sort_by(|(sa, ca), (sb, cb)| sb.cmp(sa).then_with(|| ca.cmp(cb)));

    let mut unweighted_deg = vec![0_u64; problem.columns().len()];
    let mut row_deg = vec![0_u64; problem.columns().len()];
    let mut pull = vec![0_i128; problem.columns().len()];
    for (_, r_def) in problem.rows().iter() {
        let (lo_r, hi_r) = r_def.domain_range().bounds();
        let tight_wt: u64 = match (lo_r, hi_r) {
            (Some(l), Some(u)) if u.saturating_sub(l) <= 1 => 4,
            _ => 1,
        };
        let dir: i128 = match (lo_r, hi_r) {
            (Some(l), _) if l > 0 => 1,
            (_, Some(u)) if u < 0 => -1,
            _ => 0,
        };
        for &(col, coeff) in r_def.terms() {
            if let Some(slot) = unweighted_deg.get_mut(col.slot()) {
                *slot = slot.saturating_add(1);
            }
            if let Some(slot) = row_deg.get_mut(col.slot()) {
                *slot = slot.saturating_add(tight_wt);
            }
            if dir != 0
                && let Some(pslot) = pull.get_mut(col.slot())
            {
                *pslot = pslot.saturating_add(dir.saturating_mul(i128::from(coeff)));
            }
        }
    }

    let base_prop = primal::propagator_with_structure(problem, structure_store, &base_boxes);
    let base_inputs = PropDiveInputs {
        model: PropModelView {
            problem,
            structure_store,
            active_level,
            base_boxes: &base_boxes,
            free_cols: &free_cols,
            base_prop: &base_prop,
        },
        scores: PropScores {
            costs: &costs,
            pull: &[],
        },
        control: PropControl {
            max_backtracks: 8,
            pref_rule: PropPrefRule::LocksThenCost,
        },
    };

    let per_dive_cap = nnz
        .saturating_mul(8)
        .saturating_mul(192)
        .div_ceil(1_024)
        .clamp(primal::LOCK_FIXING_WORK_FLOOR, primal::LOCK_FIXING_WORK_CAP);

    let mut best_fixed: Vec<(column::Id, i64)> = Vec::new();
    let mut best_vals: Option<Vec<i64>> = None;
    let mut best_viols = usize::MAX;

    {
        let mut dive_frame = frame.clock_mut().push_frame(per_dive_cap);
        if let Some(cand) = try_prop_fixing_order(
            &base_inputs,
            &lock_ordered,
            &mut best_fixed,
            &mut best_vals,
            &mut best_viols,
            &mut dive_frame,
            cancel,
        ) {
            return LockFixingOutcome::Candidate(cand);
        }
    }

    if !frame.is_expired() && !clock::CancelToken::flag_cancelled(cancel) && !free_cols.is_empty() {
        let constrained_inputs = PropDiveInputs {
            control: PropControl {
                pref_rule: PropPrefRule::CostEnd,
                max_backtracks: 10,
            },
            ..base_inputs
        };
        let mut constrained_ordered: Vec<(u64, column::Id)> = free_cols
            .iter()
            .map(|&col_id| {
                (
                    unweighted_deg.get(col_id.slot()).copied().unwrap_or(0),
                    col_id,
                )
            })
            .collect();
        constrained_ordered.sort_by(|(sa, ca), (sb, cb)| sb.cmp(sa).then_with(|| ca.cmp(cb)));
        let mut dive_frame = frame.clock_mut().push_frame(per_dive_cap);
        if let Some(cand) = try_prop_fixing_order(
            &constrained_inputs,
            &constrained_ordered,
            &mut best_fixed,
            &mut best_vals,
            &mut best_viols,
            &mut dive_frame,
            cancel,
        ) {
            return LockFixingOutcome::Candidate(cand);
        }
    }

    if !frame.is_expired() && !clock::CancelToken::flag_cancelled(cancel) && !free_cols.is_empty() {
        let obj_inputs = PropDiveInputs {
            control: PropControl {
                pref_rule: PropPrefRule::CostEnd,
                max_backtracks: 10,
            },
            ..base_inputs
        };
        let has_nonzero_cost = free_cols
            .iter()
            .any(|col_id| costs.get(col_id.slot()).copied().unwrap_or(0) != 0);
        if has_nonzero_cost {
            let mut obj_ordered: Vec<(u64, column::Id)> = free_cols
                .iter()
                .map(|&col_id| {
                    let abs_c = costs
                        .get(col_id.slot())
                        .copied()
                        .unwrap_or(0)
                        .unsigned_abs();
                    (abs_c, col_id)
                })
                .collect();
            obj_ordered.sort_by(|(sa, ca), (sb, cb)| sb.cmp(sa).then_with(|| ca.cmp(cb)));
            let mut dive_frame = frame.clock_mut().push_frame(per_dive_cap);
            if let Some(cand) = try_prop_fixing_order(
                &obj_inputs,
                &obj_ordered,
                &mut best_fixed,
                &mut best_vals,
                &mut best_viols,
                &mut dive_frame,
                cancel,
            ) {
                return LockFixingOutcome::Candidate(cand);
            }
        }
    }

    if !frame.is_expired() && !clock::CancelToken::flag_cancelled(cancel) && !free_cols.is_empty() {
        let tight_inputs = PropDiveInputs {
            scores: PropScores {
                pull: &pull,
                ..base_inputs.scores
            },
            control: PropControl {
                max_backtracks: 12,
                ..base_inputs.control
            },
            ..base_inputs
        };
        let mut tight_ordered: Vec<(u64, column::Id)> = free_cols
            .iter()
            .map(|&col_id| (row_deg.get(col_id.slot()).copied().unwrap_or(0), col_id))
            .collect();
        tight_ordered.sort_by(|(sa, ca), (sb, cb)| sb.cmp(sa).then_with(|| ca.cmp(cb)));
        let mut dive_frame = frame.clock_mut().push_frame(per_dive_cap);
        if let Some(cand) = try_prop_fixing_order(
            &tight_inputs,
            &tight_ordered,
            &mut best_fixed,
            &mut best_vals,
            &mut best_viols,
            &mut dive_frame,
            cancel,
        ) {
            return LockFixingOutcome::Candidate(cand);
        }
    }

    let partial = best_vals.unwrap_or_else(|| {
        base_boxes
            .iter()
            .map(|b| 0_i64.clamp(b.lower(), b.upper()))
            .collect()
    });
    let mut seed = interval_sweep::best_box_or_partial(
        problem,
        structure_store,
        active_level,
        bounds,
        partial,
    );
    if !frame.is_expired()
        && !clock::CancelToken::flag_cancelled(cancel)
        && interval_sweep::sweep_coordinate_seed(
            problem,
            &base_boxes,
            &free_cols,
            &mut seed,
            frame,
            cancel,
        )
    {
        return LockFixingOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
            point::Point::new(seed),
        ));
    }

    LockFixingOutcome::Partial {
        seed,
        fixed: best_fixed,
        free_integers,
    }
}

fn try_prop_fixing_order(
    inputs: &PropDiveInputs<'_>,
    ordered: &[(u64, column::Id)],
    best_fixed: &mut Vec<(column::Id, i64)>,
    best_vals: &mut Option<Vec<i64>>,
    best_viols: &mut usize,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> Option<candidate::CandidatePoint> {
    let mut vals = Vec::new();
    let (cand, fixed) = run_prop_fixing_order(inputs, ordered, &mut vals, frame, cancel);
    if cand.is_some() {
        return cand;
    }
    if fixed.len() > best_fixed.len() {
        *best_fixed = fixed;
    }
    let viols = primal::count_violated_rows(inputs.model.problem, &vals);
    if viols < *best_viols {
        *best_viols = viols;
        *best_vals = Some(vals);
    }

    None
}

#[derive(Clone, Copy)]
enum PropPrefRule {
    LocksThenCost,
    CostEnd,
}

#[derive(Clone, Copy)]
struct PropModelView<'a> {
    problem: &'a problem::MipProblem,
    structure_store: &'a structure::Structure,
    active_level: level::Id,
    base_boxes: &'a [domain::Bounds],
    free_cols: &'a [column::Id],
    base_prop: &'a propagation::activity::ActivityPropagator<'a>,
}

#[derive(Clone, Copy, Default)]
struct PropScores<'a> {
    costs: &'a [i64],
    pull: &'a [i128],
}

#[derive(Clone, Copy)]
struct PropControl {
    max_backtracks: u32,
    pref_rule: PropPrefRule,
}

#[derive(Clone, Copy)]
struct PropDiveInputs<'a> {
    model: PropModelView<'a>,
    scores: PropScores<'a>,
    control: PropControl,
}

fn tighten_col_value(
    prop: &mut propagation::activity::ActivityPropagator<'_>,
    col_id: column::Id,
    val: i64,
    clock: &mut clock::WorkClock,
) -> bool {
    prop.tighten(col_id, domain::Side::Lower, val)
        != propagation::activity::PropagationVerdict::Empty
        && prop.tighten(col_id, domain::Side::Upper, val)
            != propagation::activity::PropagationVerdict::Empty
        && prop.propagate(2_048, clock) != propagation::activity::PropagationVerdict::Empty
}

struct PropStackFrame {
    pos: usize,
    col: column::Id,
    val: i64,
    tightened_side: domain::Side,
    mark: propagation::activity::ActivityMark,
    undo_len: usize,
}

fn record_val(vals: &mut [i64], undo_log: &mut Vec<(usize, i64)>, slot: usize, next: i64) {
    if let Some(cell) = vals.get_mut(slot)
        && *cell != next
    {
        undo_log.push((slot, *cell));
        *cell = next;
    }
}

fn rollback_vals(vals: &mut [i64], undo_log: &mut Vec<(usize, i64)>, target_len: usize) {
    while undo_log.len() > target_len {
        if let Some((slot, old)) = undo_log.pop()
            && let Some(cell) = vals.get_mut(slot)
        {
            *cell = old;
        }
    }
}

fn tighten_col_complement(
    prop: &mut propagation::activity::ActivityPropagator<'_>,
    col_id: column::Id,
    excluded: i64,
    excluded_side: domain::Side,
    clock: &mut clock::WorkClock,
) -> bool {
    let ok = match excluded_side {
        domain::Side::Lower => excluded.checked_add(1).is_some_and(|next_lo| {
            prop.tighten(col_id, domain::Side::Lower, next_lo)
                != propagation::activity::PropagationVerdict::Empty
        }),
        domain::Side::Upper => excluded.checked_sub(1).is_some_and(|next_hi| {
            prop.tighten(col_id, domain::Side::Upper, next_hi)
                != propagation::activity::PropagationVerdict::Empty
        }),
    };
    ok && prop.propagate(2_048, clock) != propagation::activity::PropagationVerdict::Empty
}

fn run_prop_fixing_order(
    inputs: &PropDiveInputs<'_>,
    ordered: &[(u64, column::Id)],
    vals: &mut Vec<i64>,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> (Option<candidate::CandidatePoint>, Vec<(column::Id, i64)>) {
    let mut prop = inputs.model.base_prop.clone();
    let _ = prop.propagate(primal::PROP_DIVE_SWEEP_WORK, frame.clock_mut());
    *vals = inputs
        .model
        .base_boxes
        .iter()
        .map(|b| 0_i64.clamp(b.lower(), b.upper()))
        .collect();
    let mut backtracks = 0_u32;
    let mut stack: Vec<PropStackFrame> = Vec::new();
    let mut undo_log: Vec<(usize, i64)> = Vec::new();
    let mut pos = 0_usize;

    while pos < ordered.len() {
        if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
            break;
        }
        let Some(&(_, col_id)) = ordered.get(pos) else {
            break;
        };
        let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
            pos = pos.saturating_add(1);
            continue;
        };
        let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
        let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
        if lo == hi {
            record_val(vals, &mut undo_log, col_id.slot(), lo);
            pos = pos.saturating_add(1);
            continue;
        }
        let c = inputs.scores.costs.get(col_id.slot()).copied().unwrap_or(0);
        let p = inputs.scores.pull.get(col_id.slot()).copied().unwrap_or(0);
        let pref = match inputs.control.pref_rule {
            PropPrefRule::CostEnd => {
                if c < 0 {
                    hi
                } else {
                    lo
                }
            }
            PropPrefRule::LocksThenCost => {
                let lc = inputs.model.structure_store.locks.counts(
                    col_id,
                    inputs.model.active_level,
                    None,
                );
                if lc.down < lc.up {
                    lo
                } else if lc.up < lc.down {
                    hi
                } else if c > 0 || (c == 0 && p < 0) {
                    lo
                } else if c < 0 || (c == 0 && p > 0) {
                    hi
                } else {
                    0_i64.clamp(lo, hi)
                }
            }
        };
        let mark = prop.mark();
        let undo_len = undo_log.len();
        let tightened_side = if pref == lo {
            domain::Side::Lower
        } else {
            domain::Side::Upper
        };
        if tighten_col_value(&mut prop, col_id, pref, frame.clock_mut()) {
            record_val(vals, &mut undo_log, col_id.slot(), pref);
            stack.push(PropStackFrame {
                pos,
                col: col_id,
                val: pref,
                tightened_side,
                mark,
                undo_len,
            });
            pos = pos.saturating_add(1);
            continue;
        }
        prop.undo(mark);
        if backtracks < inputs.control.max_backtracks {
            backtracks = backtracks.saturating_add(1);
            if tighten_col_complement(&mut prop, col_id, pref, tightened_side, frame.clock_mut()) {
                continue;
            }
            prop.undo(mark);
            let mut unwound = false;
            while let Some(prev) = stack.pop() {
                prop.undo(prev.mark);
                rollback_vals(vals, &mut undo_log, prev.undo_len);
                if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
                    break;
                }
                if tighten_col_complement(
                    &mut prop,
                    prev.col,
                    prev.val,
                    prev.tightened_side,
                    frame.clock_mut(),
                ) {
                    pos = prev.pos;
                    unwound = true;
                    break;
                }
                prop.undo(prev.mark);
            }
            if unwound {
                continue;
            }
            break;
        }
        record_val(vals, &mut undo_log, col_id.slot(), pref);
        pos = pos.saturating_add(1);
    }

    if let primal::LpFreeOutcome::Candidate(cand) =
        rounding::build_integral_outcome(inputs.model.problem, &prop)
    {
        return (Some(cand), Vec::new());
    }
    if primal::count_violated_rows(inputs.model.problem, vals) == 0 {
        return (
            Some(candidate::CandidatePoint::ReducedIntegral(
                point::Point::new(vals.clone()),
            )),
            Vec::new(),
        );
    }

    let fixed: Vec<(column::Id, i64)> = inputs
        .model
        .free_cols
        .iter()
        .filter_map(|&col_id| {
            let (lo_ep, hi_ep) = prop.bounds(col_id)?;
            let lo = lo_ep.finite()?;
            let hi = hi_ep.finite()?;
            (lo == hi).then_some((col_id, lo))
        })
        .collect();

    (None, fixed)
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_lp::structure;

    use crate::node::candidate;
    use crate::primal::{self, lock_fixing};

    #[test]
    fn lock_fixing_backtrack_restores_vals_and_finds_forced_assignment() {
        // Construct a binary chain where fixing `a = 0` fails down the chain (`a = 0 => b = 1`,
        // `c = 0 => b = 0`), forcing `run_prop_fixing_order` to pop stack frames, restore `vals`,
        // flip `a = 1`, and verify zero violated rows.
        let mut mb = builder::Builder::new();
        let a = mb.add_column(column::Column::binary().unwrap()).unwrap();
        let b = mb.add_column(column::Column::binary().unwrap()).unwrap();
        let c = mb.add_column(column::Column::binary().unwrap()).unwrap();
        let d = mb.add_column(column::Column::binary().unwrap()).unwrap();
        let e = mb.add_column(column::Column::binary().unwrap()).unwrap();
        // Only valid solution has a = 1, b = 1, c = 1, d = 0, e = 1:
        // b + a >= 1 (if a = 0 then b = 1)
        mb.add_row(row::Row::at_least(
            vec![(a, 1), (b, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        // b - a <= 0 (if a = 0 then b = 0 -> contradicts above unless a = 1)
        mb.add_row(row::Row::at_most(
            vec![(b, 1), (a, -1)],
            0,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
        // Enforce c >= 1 and d <= 0 and a + c + e >= 3, b + d == 1.
        mb.add_row(row::Row::at_least(
            vec![(a, 1), (c, 1), (e, 1)],
            3,
            row::Origin::Model(row::Tag::new(2)),
        ))
        .unwrap();
        mb.add_row(row::Row::equal(
            vec![(b, 1), (d, 1)],
            1,
            row::Origin::Model(row::Tag::new(3)),
        ))
        .unwrap();
        // Positive objective costs prefer 0 initially, triggering backtrack when `a = 0` fails.
        let obj = mb
            .objective(vec![(a, 5), (b, 4), (c, 3), (d, 2), (e, 1)])
            .unwrap();
        mb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = mb.build();
        let store = structure::Structure::new();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut frame = clk.push_frame(100_000);

        let out = lock_fixing::lock_fixing_detailed(
            &problem,
            &store,
            level::Id::new(0),
            &[],
            &mut frame,
            None,
        );
        let lock_fixing::LockFixingOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
            pt,
        )) = out
        else {
            panic!("expected feasible candidate after backtrack, got {out:?}");
        };
        assert_eq!(primal::count_violated_rows(&problem, pt.values()), 0);
        assert_eq!(pt.values(), &[1, 1, 1, 0, 1]);
    }
}
