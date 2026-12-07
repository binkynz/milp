//! Inner incremental violation-walk loop, jump scoring, and variable move mechanics.
//!
//! # References
//!
//! - Bo Luteberget, Giorgio Sartor (2023). Feasibility jump: An LP-free Lagrangian MIP heuristic.
//!   Mathematical Programming Computation 15(2):365-388.

use milp_core::model::column;
use milp_core::space::point;
use milp_core::{clock, domain};

use crate::node::candidate;
use crate::primal::{self, jump, row_eval};

fn priced_row_violation(act: i128, b: (Option<i128>, Option<i128>)) -> Option<i128> {
    let below = b.0.map_or(Some(0), |lo| lo.checked_sub(act))?;
    let above = b.1.map_or(Some(0), |hi| act.checked_sub(hi))?;
    let v = below.max(above).max(0);
    (v <= primal::JUMP_LARGEST_VIOL).then_some(v)
}

fn row_saving(
    inc_rows: &row_eval::IncrementalRows,
    r_idx: usize,
    weight: u64,
    activity: i128,
    coeff: i64,
    shift: i128,
) -> i128 {
    let b = inc_rows.bounds_at(r_idx);
    let Some(now) = priced_row_violation(activity, b) else {
        return 0;
    };
    let after = activity
        .checked_add(i128::from(coeff).checked_mul(shift).unwrap_or(i128::MAX))
        .and_then(|moved| priced_row_violation(moved, b))
        .unwrap_or(primal::JUMP_LARGEST_VIOL);
    let w = i128::from(weight);

    w.saturating_mul(now)
        .saturating_sub(w.saturating_mul(after))
}

fn compute_jump_landing(
    inc_rows: &row_eval::IncrementalRows,
    col_slot: usize,
    cur: i64,
    box_b: domain::Bounds,
) -> Option<i128> {
    let least = i128::from(box_b.lower()) - i128::from(cur);
    let most = i128::from(box_b.upper()) - i128::from(cur);
    if least >= most {
        return None;
    }
    let adj = inc_rows.col_rows(col_slot)?;
    let mut start = 0_i128;
    let mut slope = 0_i128;
    let mut events: Vec<(i128, i128, i128)> = Vec::new();
    let mut eq_zeros: Vec<(i128, i128)> = Vec::new();
    let mut candidates: Vec<i128> =
        Vec::with_capacity(adj.len().saturating_mul(4).saturating_add(4));
    candidates.extend([least, most, -1, 1]);

    for &(r_idx, coeff) in adj {
        if coeff == 0 {
            continue;
        }
        let act = inc_rows.activity_at(r_idx);
        let b = inc_rows.bounds_at(r_idx);
        if priced_row_violation(act, b).is_none() {
            continue;
        }
        let w = i128::from(inc_rows.weight_at(r_idx));
        let c = i128::from(coeff);
        let _ = &mut eq_zeros;
        if c > 0 {
            if let Some(lo) = b.0
                && let Some(gap) = lo.checked_sub(act)
            {
                let end = primal::exact_interval_ceil(gap, c);
                let bw = w.saturating_mul(gap);
                let rw = w.saturating_mul(-c);
                if least < end {
                    start = start.saturating_add(bw);
                    slope = slope.saturating_add(rw);
                    if end <= most {
                        events.push((end, bw.saturating_neg(), rw.saturating_neg()));
                    }
                }
                candidates.extend([end.saturating_sub(1), end]);
            }
            if let Some(hi) = b.1
                && let Some(gap) = hi.checked_sub(act)
            {
                let end = primal::exact_interval_floor(gap, c);
                let bw = w.saturating_mul(gap.saturating_neg());
                let rw = w.saturating_mul(c);
                if least > end {
                    start = start.saturating_add(bw);
                    slope = slope.saturating_add(rw);
                } else if end < most {
                    events.push((end.saturating_add(1), bw, rw));
                }
                candidates.extend([end, end.saturating_add(1)]);
            }
        } else {
            let a = c.abs();
            if let Some(hi) = b.1
                && let Some(gap) = act.checked_sub(hi)
            {
                let end = primal::exact_interval_ceil(gap, a);
                let bw = w.saturating_mul(gap);
                let rw = w.saturating_mul(c);
                if least < end {
                    start = start.saturating_add(bw);
                    slope = slope.saturating_add(rw);
                    if end <= most {
                        events.push((end, bw.saturating_neg(), rw.saturating_neg()));
                    }
                }
                candidates.extend([end.saturating_sub(1), end]);
            }
            if let Some(lo) = b.0
                && let Some(gap) = act.checked_sub(lo)
            {
                let end = primal::exact_interval_floor(gap, a);
                let bw = w.saturating_mul(gap.saturating_neg());
                let rw = w.saturating_mul(-c);
                if least > end {
                    start = start.saturating_add(bw);
                    slope = slope.saturating_add(rw);
                } else if end < most {
                    events.push((end.saturating_add(1), bw, rw));
                }
                candidates.extend([end, end.saturating_add(1)]);
            }
        }
    }

    events.sort_unstable();
    eq_zeros.sort_unstable();
    candidates.retain(|&s| s != 0 && least <= s && s <= most);
    candidates.sort_unstable();
    candidates.dedup();

    let mut best: Option<(i128, i128, i128)> = None;
    let mut next = events.iter().peekable();
    let mut next_eq = eq_zeros.iter().peekable();
    for shift in candidates {
        while let Some(&(at, begin, rise)) = next.peek().copied() {
            if at > shift {
                break;
            }
            start = start.saturating_add(begin);
            slope = slope.saturating_add(rise);
            next.next();
        }
        let mut eq_hits = 0_i128;
        while let Some(&(at, hit)) = next_eq.peek().copied() {
            if at > shift {
                break;
            }
            if at == shift {
                eq_hits = eq_hits.saturating_add(hit);
            }
            next_eq.next();
        }
        let summed = start.saturating_add(slope.saturating_mul(shift));
        let replace = best.is_none_or(|(held, best_eq, at)| {
            summed < held
                || (summed == held
                    && (eq_hits > best_eq
                        || (eq_hits == best_eq
                            && (shift.abs() < at.abs()
                                || (shift.abs() == at.abs() && shift < at)))))
        });
        if replace {
            best = Some((summed, eq_hits, shift));
        }
    }

    best.map(|(_, _, shift)| shift)
}

fn landing_score(inc_rows: &row_eval::IncrementalRows, col_slot: usize, shift: i128) -> i128 {
    let Some(adj) = inc_rows.col_rows(col_slot) else {
        return 0;
    };
    adj.iter().fold(0_i128, |acc, &(r_idx, coeff)| {
        let w = inc_rows.weight_at(r_idx);
        let act = inc_rows.activity_at(r_idx);
        acc.saturating_add(row_saving(inc_rows, r_idx, w, act, coeff, shift))
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Movability {
    Fixed,
    Movable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CandidateQuality {
    Weak,
    Good,
}

struct JumpScores {
    movable: Vec<Movability>,
    landings: Vec<Option<i128>>,
    scores: Vec<i128>,
    good_cols: Vec<usize>,
    good_pos: Vec<Option<usize>>,
}

impl JumpScores {
    fn new(num_cols: usize, movable_slots: &[usize]) -> Self {
        let mut movable = vec![Movability::Fixed; num_cols];
        for &slot in movable_slots {
            if let Some(m) = movable.get_mut(slot) {
                *m = Movability::Movable;
            }
        }
        Self {
            movable,
            landings: vec![None; num_cols],
            scores: vec![0; num_cols],
            good_cols: Vec::new(),
            good_pos: vec![None; num_cols],
        }
    }

    fn set_score(&mut self, slot: usize, landing: Option<i128>, score: i128) {
        if let Some(l) = self.landings.get_mut(slot) {
            *l = landing;
        }
        if let Some(s) = self.scores.get_mut(slot) {
            *s = score;
        }
        let quality = if landing.is_some() && score > 0 {
            CandidateQuality::Good
        } else {
            CandidateQuality::Weak
        };
        self.sync_good(slot, quality);
    }

    fn add_score(&mut self, slot: usize, delta: i128) {
        if self.movable.get(slot).copied() != Some(Movability::Movable)
            || self.landings.get(slot).copied().flatten().is_none()
        {
            return;
        }
        let next = if let Some(s) = self.scores.get_mut(slot) {
            *s = s.saturating_add(delta);
            *s
        } else {
            0
        };
        let quality = if next > 0 {
            CandidateQuality::Good
        } else {
            CandidateQuality::Weak
        };
        self.sync_good(slot, quality);
    }

    fn sync_good(&mut self, slot: usize, quality: CandidateQuality) {
        let cur_pos = self.good_pos.get(slot).copied().flatten();
        match (cur_pos, quality) {
            (None, CandidateQuality::Good) => {
                let idx = self.good_cols.len();
                self.good_cols.push(slot);
                if let Some(p) = self.good_pos.get_mut(slot) {
                    *p = Some(idx);
                }
            }
            (Some(idx), CandidateQuality::Weak) => {
                let last_idx = self.good_cols.len().saturating_sub(1);
                let swapped = self.good_cols.get(last_idx).copied();
                self.good_cols.swap_remove(idx);
                if idx != last_idx
                    && let Some(moved_slot) = swapped
                    && let Some(mp) = self.good_pos.get_mut(moved_slot)
                {
                    *mp = Some(idx);
                }
                if let Some(p) = self.good_pos.get_mut(slot) {
                    *p = None;
                }
            }
            (Some(_), CandidateQuality::Good) | (None, CandidateQuality::Weak) => {}
        }
    }

    fn reland(
        &mut self,
        inc_rows: &row_eval::IncrementalRows,
        slot: usize,
        cur: i64,
        box_b: domain::Bounds,
    ) -> u64 {
        let deg = inc_rows
            .col_rows(slot)
            .map_or(0_u64, |adj| u64::try_from(adj.len()).unwrap_or(u64::MAX));
        let landing = compute_jump_landing(inc_rows, slot, cur, box_b);
        let score = landing.map_or(0, |shift| landing_score(inc_rows, slot, shift));
        self.set_score(slot, landing, score);

        deg.saturating_mul(3).saturating_add(1)
    }
}

fn apply_jump_with_scores(
    inc_rows: &mut row_eval::IncrementalRows,
    scores: &mut JumpScores,
    values: &mut [i64],
    base_boxes: &[domain::Bounds],
    col_slot: usize,
) -> u64 {
    let Some(shift) = scores.landings.get(col_slot).copied().flatten() else {
        return 1;
    };
    let cur = values.get(col_slot).copied().unwrap_or(0);
    let Ok(moved) = i64::try_from(i128::from(cur).saturating_add(shift)) else {
        scores.set_score(col_slot, None, 0);
        return 1;
    };
    if moved == cur {
        scores.set_score(col_slot, None, 0);
        return 1;
    }

    let mut work = 0_u64;
    let adj_len = inc_rows.col_rows(col_slot).map_or(0, |a| a.len());
    for idx in 0..adj_len {
        let Some(&(r_idx, coeff)) = inc_rows.col_rows(col_slot).and_then(|adj| adj.get(idx)) else {
            continue;
        };
        let before = inc_rows.activity_at(r_idx);
        let after = before.saturating_add(i128::from(coeff).saturating_mul(shift));
        let w = inc_rows.weight_at(r_idx);
        let r_len = inc_rows.row_cols(r_idx).map_or(0, |r| r.len());
        for t_idx in 0..r_len {
            let Some(&(other, o_coeff)) = inc_rows.row_cols(r_idx).and_then(|rc| rc.get(t_idx))
            else {
                continue;
            };
            if other == col_slot {
                continue;
            }
            if let Some(o_shift) = scores.landings.get(other).copied().flatten() {
                let s_after = row_saving(inc_rows, r_idx, w, after, o_coeff, o_shift);
                let s_before = row_saving(inc_rows, r_idx, w, before, o_coeff, o_shift);
                scores.add_score(other, s_after.saturating_sub(s_before));
            }
        }
        work = work.saturating_add(u64::try_from(r_len).unwrap_or(u64::MAX).saturating_mul(2));
    }

    inc_rows.apply_move(values, col_slot, moved);
    let box_b = base_boxes
        .get(col_slot)
        .copied()
        .unwrap_or(domain::Bounds::ZERO);
    work.saturating_add(scores.reland(inc_rows, col_slot, moved, box_b))
}

pub(crate) fn run_jump_walk(
    req: &jump::JumpRequest<'_>,
    rng: &mut clock::DeterministicRng,
    frame: &mut clock::ClockFrame<'_>,
) -> primal::LpFreeOutcome {
    let problem = req.problem;
    let active_level = req.active_level;
    let bounds = req.bounds;
    let seed_values = req.seed_values;
    let cutoff_linear = req.cutoff_linear;
    let cfg = req.config;
    let cancel = req.cancel;
    let base_boxes = primal::active_bounds_vec(problem, bounds);
    let costs = primal::level_costs(problem, active_level);
    let mut values: Vec<i64> = base_boxes
        .iter()
        .enumerate()
        .map(|(i, b)| {
            seed_values
                .get(i)
                .copied()
                .unwrap_or(0)
                .clamp(b.lower(), b.upper())
        })
        .collect();

    let extra_cutoff_row = cutoff_linear.map(|rhs| {
        let terms = problem
            .objectives()
            .level(active_level)
            .and_then(|l| problem.objectives().objective(l.objective()))
            .map_or(&[][..], |o| o.terms());
        (terms, rhs)
    });

    let mut inc_rows =
        row_eval::IncrementalRows::with_mode(problem, &values, extra_cutoff_row, cfg.row_mode);
    frame.record(clock::CounterFamily::Scan, inc_rows.setup_nnz().max(1));

    let allow_continuous_moves = cfg.row_mode == primal::JumpRowMode::UnwidenedAllColumns;
    let int_cols: Vec<column::Id> = problem
        .columns()
        .iter()
        .filter(|(id, c)| {
            (allow_continuous_moves || c.integrality() == column::Integrality::Integer)
                && base_boxes.get(id.slot()).is_some_and(|b| !b.is_fixed())
        })
        .map(|(id, _)| id)
        .collect();

    if int_cols.is_empty() {
        if inc_rows.viol_count() == 0 {
            return primal::LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                point::Point::new(values),
            ));
        }
        return primal::LpFreeOutcome::NoPoint;
    }

    let movable_slots: Vec<usize> = int_cols.iter().map(|c| c.slot()).collect();
    let mut scores = JumpScores::new(problem.columns().len(), &movable_slots);
    for &col_slot in &movable_slots {
        if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
            break;
        }
        let Some(&box_b) = base_boxes.get(col_slot) else {
            continue;
        };
        let cur = values.get(col_slot).copied().unwrap_or(box_b.lower());
        let reads = scores.reland(&inc_rows, col_slot, cur, box_b);
        frame.record(clock::CounterFamily::Polish, reads);
    }

    let mut best_viols = inc_rows.viol_count();
    let mut best_values = values.clone();
    let mut reference_penalty = inc_rows.penalty();
    let mut last_progress_spent = frame.elapsed_raw();

    while !frame.is_expired() && !clock::CancelToken::flag_cancelled(cancel) {
        if best_viols == 0 {
            for _pass in 0..2 {
                for &col_id in &int_cols {
                    if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
                        break;
                    }
                    if problem
                        .columns()
                        .get(col_id)
                        .is_some_and(|d| d.integrality() != column::Integrality::Integer)
                    {
                        continue;
                    }
                    let cost = costs.get(col_id.slot()).copied().unwrap_or(0);
                    if cost == 0 {
                        continue;
                    }
                    let Some(b) = base_boxes.get(col_id.slot()).copied() else {
                        continue;
                    };
                    let cur = best_values.get(col_id.slot()).copied().unwrap_or(b.lower());
                    let extreme = if cost > 0 { b.lower() } else { b.upper() };
                    let step = if cost > 0 {
                        cur.saturating_sub(1).clamp(b.lower(), b.upper())
                    } else {
                        cur.saturating_add(1).clamp(b.lower(), b.upper())
                    };
                    for cand in [extreme, step] {
                        if cand == cur {
                            frame.record(clock::CounterFamily::Polish, 1);
                            continue;
                        }
                        let (new_viols, _, deg) = inc_rows.eval_move(col_id.slot(), cur, cand);
                        frame.record(clock::CounterFamily::Polish, deg.max(1));
                        if new_viols == 0 {
                            inc_rows.apply_move(&mut best_values, col_id.slot(), cand);
                            break;
                        }
                    }
                }
            }
            return primal::LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                point::Point::new(best_values),
            ));
        }

        if frame.elapsed_raw().saturating_sub(last_progress_spent) >= cfg.idle_limit {
            break;
        }

        let sample_n = usize::try_from(cfg.sample.max(1)).unwrap_or(35);
        let good_len = scores.good_cols.len();
        if good_len > 0 {
            let mut best: Option<(i128, usize)> = None;
            if good_len <= sample_n {
                for &slot in &scores.good_cols {
                    let s = scores.scores.get(slot).copied().unwrap_or(0);
                    if best.is_none_or(|(bs, bc)| s > bs || (s == bs && slot < bc)) {
                        best = Some((s, slot));
                    }
                }
            } else {
                for _ in 0..sample_n {
                    let pick =
                        usize::try_from(rng.next_bounded(u64::try_from(good_len).unwrap_or(1)))
                            .unwrap_or(0);
                    if let Some(&slot) = scores.good_cols.get(pick) {
                        let s = scores.scores.get(slot).copied().unwrap_or(0);
                        if best.is_none_or(|(bs, bc)| s > bs || (s == bs && slot < bc)) {
                            best = Some((s, slot));
                        }
                    }
                }
            }
            if let Some((_, chosen_slot)) = best {
                let work = apply_jump_with_scores(
                    &mut inc_rows,
                    &mut scores,
                    &mut values,
                    &base_boxes,
                    chosen_slot,
                );
                frame.record(clock::CounterFamily::Polish, work.max(1));
                let viols = inc_rows.viol_count();
                if viols < best_viols {
                    best_viols = viols;
                    best_values = values.clone();
                }
                let new_p = inc_rows.penalty();
                if new_p.saturating_mul(10) <= reference_penalty.saturating_mul(9) {
                    reference_penalty = new_p;
                    last_progress_spent = frame.elapsed_raw();
                }
                continue;
            }
        }

        // Local minimum (`good_cols` empty): increment weights on violated rows only and escape.
        let bump = inc_rows.bump_broken_weights(cfg.weight_cap.max(2));
        frame.record(clock::CounterFamily::Polish, bump.reads.max(1));
        if bump.cap_action == row_eval::WeightCapAction::Halved {
            for &col_slot in &movable_slots {
                if let Some(shift) = scores.landings.get(col_slot).copied().flatten() {
                    let s = landing_score(&inc_rows, col_slot, shift);
                    scores.set_score(col_slot, Some(shift), s);
                }
            }
            frame.record(clock::CounterFamily::Polish, inc_rows.setup_nnz().max(1));
        } else {
            let broken_len = inc_rows.broken_rows().len();
            for b_idx in 0..broken_len {
                let Some(&r_idx) = inc_rows.broken_rows().get(b_idx) else {
                    continue;
                };
                let act = inc_rows.activity_at(r_idx);
                let b = inc_rows.bounds_at(r_idx);
                if priced_row_violation(act, b).is_none() {
                    continue;
                }
                let r_len = inc_rows.row_cols(r_idx).map_or(0, |r| r.len());
                for t_idx in 0..r_len {
                    let Some(&(other, o_coeff)) =
                        inc_rows.row_cols(r_idx).and_then(|rc| rc.get(t_idx))
                    else {
                        continue;
                    };
                    if let Some(o_shift) = scores.landings.get(other).copied().flatten() {
                        let ds = row_saving(&inc_rows, r_idx, 1, act, o_coeff, o_shift);
                        scores.add_score(other, ds);
                    }
                }
            }
        }

        if let Some(&r_idx) = (!inc_rows.broken_rows().is_empty())
            .then(|| {
                let draw = usize::try_from(
                    rng.next_bounded(u64::try_from(inc_rows.broken_rows().len()).unwrap_or(1)),
                )
                .unwrap_or(0);
                inc_rows.broken_rows().get(draw)
            })
            .flatten()
        {
            let mut best_esc: Option<(i128, usize)> = None;
            let row_terms = inc_rows
                .row_cols(r_idx)
                .map(<[(usize, i64)]>::to_vec)
                .unwrap_or_default();
            for (slot, _) in row_terms {
                if scores.movable.get(slot).copied() != Some(Movability::Movable) {
                    continue;
                }
                if let Some(&box_b) = base_boxes.get(slot) {
                    let cur = values.get(slot).copied().unwrap_or(box_b.lower());
                    let reads = scores.reland(&inc_rows, slot, cur, box_b);
                    frame.record(clock::CounterFamily::Polish, reads);
                }
                if scores.landings.get(slot).copied().flatten().is_some() {
                    let s = scores.scores.get(slot).copied().unwrap_or(0);
                    if best_esc.is_none_or(|(bs, bc)| s > bs || (s == bs && slot < bc)) {
                        best_esc = Some((s, slot));
                    }
                }
            }
            if let Some((_, chosen_slot)) = best_esc {
                let work = apply_jump_with_scores(
                    &mut inc_rows,
                    &mut scores,
                    &mut values,
                    &base_boxes,
                    chosen_slot,
                );
                frame.record(clock::CounterFamily::Polish, work.max(1));
                let viols = inc_rows.viol_count();
                if viols < best_viols {
                    best_viols = viols;
                    best_values = values.clone();
                }
                let new_p = inc_rows.penalty();
                if new_p.saturating_mul(10) <= reference_penalty.saturating_mul(9) {
                    reference_penalty = new_p;
                    last_progress_spent = frame.elapsed_raw();
                }
            }
        }
    }

    if clock::CancelToken::flag_cancelled(cancel) {
        return primal::LpFreeOutcome::Cancelled;
    }
    if best_viols == 0 {
        primal::LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
            point::Point::new(best_values),
        ))
    } else {
        primal::LpFreeOutcome::NoPoint
    }
}
