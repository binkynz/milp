//! Exact integer one-opt interval coordinate sweeping and partial lock-fixing seeds.

use std::sync::atomic::AtomicBool;

use milp_core::model::{column, level, problem};
use milp_core::{clock, domain};
use milp_lp::structure;

use crate::node::candidate;
use crate::primal::{self, lock_fixing, rounding, row_eval};

fn exact_row_shift_interval(
    activity: i128,
    bounds: (Option<i128>, Option<i128>),
    coeff: i128,
) -> Option<(Option<i128>, Option<i128>)> {
    if coeff == 0 {
        let holds =
            bounds.0.is_none_or(|lo| lo <= activity) && bounds.1.is_none_or(|hi| activity <= hi);
        return holds.then_some((None, None));
    }
    let below = |side: i128| side.checked_sub(activity);
    let (low, high) = if coeff > 0 {
        (
            bounds
                .0
                .map(|side| below(side).map(|gap| primal::exact_interval_ceil(gap, coeff))),
            bounds
                .1
                .map(|side| below(side).map(|gap| primal::exact_interval_floor(gap, coeff))),
        )
    } else {
        (
            bounds
                .1
                .map(|side| below(side).map(|gap| primal::exact_interval_ceil(gap, coeff))),
            bounds
                .0
                .map(|side| below(side).map(|gap| primal::exact_interval_floor(gap, coeff))),
        )
    };
    let start = match low {
        Some(Some(s)) => Some(s),
        Some(None) => return None,
        None => None,
    };
    let end = match high {
        Some(Some(e)) => Some(e),
        Some(None) => return None,
        None => None,
    };
    if let (Some(s), Some(e)) = (start, end)
        && s > e
    {
        return None;
    }

    Some((start, end))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TieDirection {
    TowardZero,
    AwayFromZero,
}

fn best_column_interval_shift(
    adj: &[(usize, i64)],
    activities: &[Option<i128>],
    row_bounds: &[(Option<i128>, Option<i128>)],
    value: i64,
    bounds: domain::Bounds,
    tie_dir: TieDirection,
) -> i128 {
    if bounds.lower() >= bounds.upper() {
        return 0;
    }
    let least = i128::from(bounds.lower()) - i128::from(value);
    let most = i128::from(bounds.upper()) - i128::from(value);
    let mut events: Vec<(i128, i64)> = Vec::new();
    for &(r_idx, coeff) in adj {
        let (Some(Some(act)), Some(&rb)) = (activities.get(r_idx), row_bounds.get(r_idx)) else {
            continue;
        };
        let Some((start_opt, end_opt)) = exact_row_shift_interval(*act, rb, i128::from(coeff))
        else {
            continue;
        };
        let start = start_opt.map_or(least, |s| s.max(least));
        let end = end_opt.map_or(most, |e| e.min(most));
        if start > end {
            continue;
        }
        events.push((start, 1));
        if end < most {
            events.push((end.saturating_add(1), -1));
        }
    }
    events.sort_unstable();

    let cur = i128::from(value);
    let mut best: Option<(i128, u64)> = None;
    let mut met = 0_i64;
    let mut at = least;
    let mut next = events.iter().peekable();
    loop {
        while let Some(&(shift, change)) = next.peek().copied() {
            if shift > at {
                break;
            }
            met = met.saturating_add(change);
            next.next();
        }
        let end = next
            .peek()
            .map_or(most, |&(shift, _)| (shift - 1).min(most));
        let count = u64::try_from(met.max(0)).unwrap_or(0);
        let nearest = (-cur).clamp(at, end);
        for cand_shift in [at, end, nearest, 0_i128] {
            if cand_shift < at || cand_shift > end {
                continue;
            }
            let replace = match best {
                None => true,
                Some((best_shift, best_met)) => {
                    if count != best_met {
                        count > best_met
                    } else {
                        let near = cur.saturating_add(cand_shift).saturating_abs();
                        let held = cur.saturating_add(best_shift).saturating_abs();
                        if near != held {
                            match tie_dir {
                                TieDirection::TowardZero => near < held,
                                TieDirection::AwayFromZero => near > held,
                            }
                        } else {
                            cand_shift < best_shift
                        }
                    }
                }
            };
            if replace {
                best = Some((cand_shift, count));
            }
        }
        if end >= most {
            break;
        }
        at = end.saturating_add(1);
    }

    best.map_or(0, |(shift, _)| shift)
}

/// Exact 1-opt column-shift sweep maximizing met row count over all columns (Berthold 2006).
pub(crate) fn exact_interval_sweep(
    problem: &problem::MipProblem,
    base_boxes: &[domain::Bounds],
    values: &mut [i64],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> bool {
    let num_cols = problem.columns().len();
    let num_rows = problem.rows().len();
    let mut col_rows: Vec<Vec<(usize, i64)>> = vec![Vec::new(); num_cols];
    let mut activities: Vec<Option<i128>> = Vec::with_capacity(num_rows);
    let mut row_bounds: Vec<(Option<i128>, Option<i128>)> = Vec::with_capacity(num_rows);
    let mut row_met: Vec<bool> = Vec::with_capacity(num_rows);
    let mut broken = 0_usize;
    let mut setup_reads = 0_u64;

    for (r_idx, (_, r_def)) in problem.rows().iter().enumerate() {
        let mut act: Option<i128> = Some(0);
        for &(col, coeff) in r_def.terms() {
            if let Some(adj) = col_rows.get_mut(col.slot()) {
                adj.push((r_idx, coeff));
            }
            let v = values.get(col.slot()).copied().unwrap_or(0);
            act =
                act.and_then(|acc| acc.checked_add(i128::from(coeff).checked_mul(i128::from(v))?));
            setup_reads = setup_reads.saturating_add(1);
        }
        let (lo_r, hi_r) = r_def.bounds();
        let rb = (lo_r.map(i128::from), hi_r.map(i128::from));
        let met =
            act.is_some_and(|a| rb.0.is_none_or(|lo| a >= lo) && rb.1.is_none_or(|hi| a <= hi));
        if !met {
            broken = broken.saturating_add(1);
        }
        activities.push(act);
        row_bounds.push(rb);
        row_met.push(met);
        setup_reads = setup_reads.saturating_add(1);
    }
    frame.record(clock::CounterFamily::Scan, setup_reads.max(1));
    if broken == 0 {
        return true;
    }

    for sweep in 0_u32..5 {
        if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
            break;
        }
        let started_broken = broken;
        for (col_slot, adj) in col_rows.iter().enumerate() {
            if broken == 0 || frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
                break;
            }
            let Some(&b) = base_boxes.get(col_slot) else {
                continue;
            };
            let cur = values.get(col_slot).copied().unwrap_or(0);
            let reads = u64::try_from(adj.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(2)
                .saturating_add(1);
            let tie_dir = if sweep == 0 {
                TieDirection::TowardZero
            } else {
                TieDirection::AwayFromZero
            };
            let shift = best_column_interval_shift(adj, &activities, &row_bounds, cur, b, tie_dir);
            frame.record(clock::CounterFamily::Scan, reads);
            let Ok(moved) = i64::try_from(i128::from(cur).saturating_add(shift)) else {
                continue;
            };
            if shift == 0 || moved == cur {
                continue;
            }
            if let Some(cell) = values.get_mut(col_slot) {
                *cell = moved;
            }
            for &(r_idx, coeff) in adj {
                let (Some(act_slot), Some(&rb), Some(met_slot)) = (
                    activities.get_mut(r_idx),
                    row_bounds.get(r_idx),
                    row_met.get_mut(r_idx),
                ) else {
                    continue;
                };
                let was_met = *met_slot;
                *act_slot =
                    act_slot.and_then(|acc| acc.checked_add(i128::from(coeff).checked_mul(shift)?));
                let now_met = act_slot.is_some_and(|a| {
                    rb.0.is_none_or(|lo| a >= lo) && rb.1.is_none_or(|hi| a <= hi)
                });
                *met_slot = now_met;
                match (was_met, now_met) {
                    (true, false) => broken = broken.saturating_add(1),
                    (false, true) => broken = broken.saturating_sub(1),
                    (true, true) | (false, false) => {}
                }
            }
        }
        if broken == 0 || broken >= started_broken {
            break;
        }
    }

    broken == 0
}

pub(crate) fn sweep_coordinate_seed(
    problem: &problem::MipProblem,
    base_boxes: &[domain::Bounds],
    free_cols: &[column::Id],
    values: &mut [i64],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> bool {
    let mut inc_rows = row_eval::IncrementalRows::new(problem, values, None);
    frame.record(clock::CounterFamily::Scan, inc_rows.setup_nnz().max(1));
    if inc_rows.viol_count() == 0 {
        return true;
    }
    let mut trials = Vec::with_capacity(12);
    for _pass in 0..3 {
        let mut improved = false;
        for &col_id in free_cols {
            if frame.is_expired()
                || clock::CancelToken::flag_cancelled(cancel)
                || inc_rows.viol_count() == 0
            {
                break;
            }
            let Some(b) = base_boxes.get(col_id.slot()).copied() else {
                continue;
            };
            let cur = values.get(col_id.slot()).copied().unwrap_or(b.lower());
            let mut best_cand = cur;
            let mut best_viols = inc_rows.viol_count();
            let mut best_pen = inc_rows.penalty();
            primal::collect_jump_trials(&inc_rows, col_id.slot(), cur, b, 6, &mut trials);
            if !trials.contains(&0) {
                let z = 0_i64.clamp(b.lower(), b.upper());
                if z != cur && !trials.contains(&z) {
                    trials.push(z);
                }
            }
            for &cand in &trials {
                if cand == cur {
                    continue;
                }
                let (nv, np, deg) = inc_rows.eval_move(col_id.slot(), cur, cand);
                frame.record(clock::CounterFamily::Scan, deg.max(1));
                if nv < best_viols || (nv == best_viols && np < best_pen) {
                    best_viols = nv;
                    best_pen = np;
                    best_cand = cand;
                }
            }
            if best_cand != cur {
                inc_rows.apply_move(values, col_id.slot(), best_cand);
                improved = true;
            }
        }
        if !improved
            || inc_rows.viol_count() == 0
            || frame.is_expired()
            || clock::CancelToken::flag_cancelled(cancel)
        {
            break;
        }
    }

    inc_rows.viol_count() == 0
}

/// Runs a fast LP-free lock- and cost-guided constructive propagation pass (Gamrath et al. 2019),
/// returning either a feasible integral candidate or the lowest-violation starting assignment for
/// downstream walk repair.
pub fn lock_fixing_seed(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    active_level: level::Id,
    bounds: &[domain::Bounds],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<candidate::CandidatePoint, Vec<i64>> {
    match lock_fixing::lock_fixing_detailed(
        problem,
        structure_store,
        active_level,
        bounds,
        frame,
        cancel,
    ) {
        lock_fixing::LockFixingOutcome::Candidate(cand) => Ok(cand),
        lock_fixing::LockFixingOutcome::Partial { seed, .. } => Err(seed),
    }
}

pub(crate) fn best_box_or_partial(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    active_level: level::Id,
    bounds: &[domain::Bounds],
    partial: Vec<i64>,
) -> Vec<i64> {
    let box_seed = rounding::best_box_seed(problem, structure_store, active_level, bounds);
    if primal::count_violated_rows(problem, &partial)
        < primal::count_violated_rows(problem, &box_seed)
    {
        partial
    } else {
        box_seed
    }
}
