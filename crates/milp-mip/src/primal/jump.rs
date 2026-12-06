//! LP-free weighted-violation walk heuristics: [`FeasibilityJump`], [`CutoffJump`], and
//! [`Breakout`] local repair.
//!
//! # References
//!
//! - Bo Luteberget, Giorgio Sartor (2023). Feasibility jump: An LP-free Lagrangian MIP heuristic.
//!   Mathematical Programming Computation 15(2):365-388.

use std::sync::atomic::AtomicBool;

use milp_core::model::{column, level, problem, row};
use milp_core::space::point;
use milp_core::{clock, domain};

use crate::node::candidate;
use crate::primal;

const BREAKOUT_MAX_IDLE: u32 = 16;

/// Walk focus mode for [`FeasibilityJump`] and [`CutoffJump`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WalkFocus {
    /// Sample uniformly from columns with positive score.
    Uniform,
    /// Bias sampling toward variables appearing in violated rows.
    #[default]
    ViolatedRow,
}

/// Row projection mode for [`FeasibilityJump`] and [`CutoffJump`].
/// Parameters controlling [`FeasibilityJump`] and [`CutoffJump`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JumpConfig {
    /// Number of candidate variables sampled per step (default `35`).
    pub sample: u32,
    /// Maximum work units spent without a 10% weighted-penalty reduction (default `64_000`).
    pub idle_limit: u64,
    /// Row weight threshold triggering halving (default `1 << 20`).
    pub weight_cap: u64,
    /// Sampling focus mode.
    pub focus: WalkFocus,
    /// Constraint-row projection mode.
    pub row_mode: primal::JumpRowMode,
}

impl Default for JumpConfig {
    fn default() -> Self {
        Self {
            sample: 35,
            idle_limit: 64_000,
            weight_cap: primal::JUMP_DEFAULT_WEIGHT_CAP,
            focus: WalkFocus::ViolatedRow,
            row_mode: primal::JumpRowMode::WidenedContinuous,
        }
    }
}

impl JumpConfig {
    /// Creates default [`JumpConfig`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Request parameters for [`FeasibilityJump`] and [`CutoffJump`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct JumpRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Active column bounds.
    pub bounds: &'a [domain::Bounds],
    /// Initial integer assignment seed.
    pub seed_values: &'a [i64],
    /// Optional linear objective cutoff `c^T x <= target_linear`.
    pub cutoff_linear: Option<i128>,
    /// Jump configuration parameters.
    pub config: JumpConfig,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> JumpRequest<'a> {
    /// Creates a feasibility-jump request.
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        active_level: level::Id,
        bounds: &'a [domain::Bounds],
        seed_values: &'a [i64],
        config: JumpConfig,
    ) -> Self {
        Self {
            problem,
            active_level,
            bounds,
            seed_values,
            cutoff_linear: None,
            config,
            cancel: None,
        }
    }

    /// Attaches an optional objective cutoff `c^T x <= target_linear`.
    #[must_use]
    pub const fn with_cutoff(mut self, target_linear: i128) -> Self {
        self.cutoff_linear = Some(target_linear);
        self
    }

    /// Attaches a cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// LP-free weighted-violation random-walk feasibility heuristic (Luteberget & Sartor 2023).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeasibilityJump;

impl FeasibilityJump {
    /// Creates a [`FeasibilityJump`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Runs weighted-violation local search from `req` using deterministic `rng`.
    pub fn run(
        &self,
        req: &JumpRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> primal::LpFreeOutcome {
        run_jump_walk(req, rng, frame)
    }
}

/// Objective-bounded feasibility jump targeting `c^T x <= target_linear` for incumbent polishing.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CutoffJump;

impl CutoffJump {
    /// Creates a [`CutoffJump`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Runs cutoff-constrained local search from `req`.
    pub fn run(
        &self,
        req: &JumpRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> primal::LpFreeOutcome {
        run_jump_walk(req, rng, frame)
    }
}

/// Request parameters for [`Breakout::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct BreakoutRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Active column bounds.
    pub bounds: &'a [domain::Bounds],
    /// Initial integer assignment seed.
    pub seed_values: &'a [i64],
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> BreakoutRequest<'a> {
    /// Creates a [`BreakoutRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        active_level: level::Id,
        bounds: &'a [domain::Bounds],
        seed_values: &'a [i64],
    ) -> Self {
        Self {
            problem,
            active_level,
            bounds,
            seed_values,
            cancel: None,
        }
    }

    /// Attaches a cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Weighted-violation breakout repair heuristic with greedy cover/gate opener selection.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Breakout;

impl Breakout {
    /// Creates a [`Breakout`] repair driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Attempts weighted-violation repair with up to `BREAKOUT_MAX_IDLE` non-improving rounds
    /// and a closing cost-reducing pass once zero violations are reached.
    pub fn run(
        &self,
        req: &BreakoutRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> primal::LpFreeOutcome {
        let problem = req.problem;
        let active_level = req.active_level;
        let bounds = req.bounds;
        let seed_values = req.seed_values;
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

        // Maintain incremental row activities and column-to-row adjacency for O(degree) move eval.
        let mut inc_rows = primal::IncrementalRows::new(problem, &values, None);
        frame.record(clock::CounterFamily::Scan, inc_rows.setup_nnz().max(1));
        let mut best_viols = inc_rows.viol_count();
        let mut best_values = values.clone();
        let mut best_penalty: u128 = inc_rows.penalty();
        let mut idle_rounds = 0_u32;

        while !frame.is_expired() && !primal::is_cancelled(cancel) {
            if best_viols == 0 {
                // Closing pass: try improving objective without introducing row violations.
                for (col_id, col_def) in problem.columns().iter() {
                    if frame.is_expired() || primal::is_cancelled(cancel) {
                        break;
                    }
                    if col_def.integrality() != column::Integrality::Integer {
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
                    let step_target = if cost > 0 { b.lower() } else { b.upper() };
                    if step_target != cur {
                        let (new_viols, _, deg) =
                            inc_rows.eval_move(col_id.slot(), cur, step_target);
                        frame.record(clock::CounterFamily::Polish, deg.max(1));
                        if new_viols == 0 {
                            inc_rows.apply_move(&mut best_values, col_id.slot(), step_target);
                        }
                    } else {
                        frame.record(clock::CounterFamily::Polish, 1);
                    }
                }
                return primal::LpFreeOutcome::Candidate(
                    candidate::CandidatePoint::ReducedIntegral(point::Point::new(best_values)),
                );
            }

            let mut improved_round = false;
            for r_idx in 0..problem.rows().len() {
                if frame.is_expired() || primal::is_cancelled(cancel) {
                    break;
                }
                let Some(r_id) = u32::try_from(r_idx).ok().map(row::Id::new) else {
                    continue;
                };
                let Some(row_def) = problem.rows().get(r_id) else {
                    continue;
                };
                if inc_rows.row_violation_at(r_idx) == 0 {
                    continue;
                }
                let r_act = inc_rows.activity_at(r_idx);
                let r_lo = inc_rows.lower_at(r_idx).unwrap_or(i128::MIN);
                for &(col_id, coeff) in row_def.terms() {
                    if frame.is_expired() || primal::is_cancelled(cancel) {
                        break;
                    }
                    if coeff == 0 {
                        continue;
                    }
                    let Some(col_def) = problem.columns().get(col_id) else {
                        continue;
                    };
                    if col_def.integrality() != column::Integrality::Integer {
                        continue;
                    }
                    let Some(b) = base_boxes.get(col_id.slot()).copied() else {
                        continue;
                    };
                    if b.is_fixed() {
                        continue;
                    }
                    let cur = values.get(col_id.slot()).copied().unwrap_or(b.lower());
                    let step = if r_act < r_lo {
                        if coeff > 0 { 1 } else { -1 }
                    } else if coeff > 0 {
                        -1
                    } else {
                        1
                    };
                    let cand_val = cur.saturating_add(step).clamp(b.lower(), b.upper());
                    if cand_val == cur {
                        continue;
                    }
                    let before_p = inc_rows.penalty();
                    let (new_viols, after_p, deg) =
                        inc_rows.eval_move(col_id.slot(), cur, cand_val);
                    frame.record(clock::CounterFamily::Polish, deg.max(1));
                    if after_p < before_p {
                        inc_rows.apply_move(&mut values, col_id.slot(), cand_val);
                        improved_round = true;
                        if new_viols < best_viols {
                            best_viols = new_viols;
                            best_values = values.clone();
                        }
                    }
                }
            }
            if !improved_round {
                let bump_cost = inc_rows.bump_violated_weights(primal::JUMP_DEFAULT_WEIGHT_CAP);
                frame.record(clock::CounterFamily::Scan, bump_cost.max(1));
            }

            let cur_p = inc_rows.penalty();
            if cur_p.saturating_mul(100) < best_penalty.saturating_mul(99) {
                best_penalty = cur_p;
                idle_rounds = 0;
            } else {
                idle_rounds = idle_rounds.saturating_add(1);
            }
            if idle_rounds >= BREAKOUT_MAX_IDLE {
                break;
            }
            if !improved_round {
                let _ = rng.next_u64();
            }
        }

        if primal::is_cancelled(cancel) {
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
}

fn priced_row_violation(act: i128, b: (Option<i128>, Option<i128>)) -> Option<i128> {
    let below = b.0.map_or(Some(0), |lo| lo.checked_sub(act))?;
    let above = b.1.map_or(Some(0), |hi| act.checked_sub(hi))?;
    let v = below.max(above).max(0);
    (v <= primal::JUMP_LARGEST_VIOL).then_some(v)
}

fn row_saving(
    inc_rows: &primal::IncrementalRows,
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
    inc_rows: &primal::IncrementalRows,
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
    candidates.retain(|&s| s != 0 && least <= s && s <= most);
    candidates.sort_unstable();
    candidates.dedup();

    let mut best: Option<(i128, i128)> = None;
    let mut next = events.iter().peekable();
    for shift in candidates {
        while let Some(&(at, begin, rise)) = next.peek().copied() {
            if at > shift {
                break;
            }
            start = start.saturating_add(begin);
            slope = slope.saturating_add(rise);
            next.next();
        }
        let summed = start.saturating_add(slope.saturating_mul(shift));
        let replace = best.is_none_or(|(held, at)| {
            summed < held
                || (summed == held
                    && (shift.abs() < at.abs() || (shift.abs() == at.abs() && shift < at)))
        });
        if replace {
            best = Some((summed, shift));
        }
    }

    best.map(|(_, shift)| shift)
}

fn landing_score(inc_rows: &primal::IncrementalRows, col_slot: usize, shift: i128) -> i128 {
    let Some(adj) = inc_rows.col_rows(col_slot) else {
        return 0;
    };
    adj.iter().fold(0_i128, |acc, &(r_idx, coeff)| {
        let w = inc_rows.weight_at(r_idx);
        let act = inc_rows.activity_at(r_idx);
        acc.saturating_add(row_saving(inc_rows, r_idx, w, act, coeff, shift))
    })
}

struct JumpScores {
    movable: Vec<bool>,
    landings: Vec<Option<i128>>,
    scores: Vec<i128>,
    good_cols: Vec<usize>,
    good_pos: Vec<Option<usize>>,
}

impl JumpScores {
    fn new(num_cols: usize, movable_slots: &[usize]) -> Self {
        let mut movable = vec![false; num_cols];
        for &slot in movable_slots {
            if let Some(m) = movable.get_mut(slot) {
                *m = true;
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
        self.sync_good(slot, landing.is_some() && score > 0);
    }

    fn add_score(&mut self, slot: usize, delta: i128) {
        if !self.movable.get(slot).copied().unwrap_or(false)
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
        self.sync_good(slot, next > 0);
    }

    fn sync_good(&mut self, slot: usize, is_good: bool) {
        let cur_pos = self.good_pos.get(slot).copied().flatten();
        match (cur_pos, is_good) {
            (None, true) => {
                let idx = self.good_cols.len();
                self.good_cols.push(slot);
                if let Some(p) = self.good_pos.get_mut(slot) {
                    *p = Some(idx);
                }
            }
            (Some(idx), false) => {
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
            (Some(_), true) | (None, false) => {}
        }
    }

    fn reland(
        &mut self,
        inc_rows: &primal::IncrementalRows,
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
    inc_rows: &mut primal::IncrementalRows,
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

fn run_jump_walk(
    req: &JumpRequest<'_>,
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
        primal::IncrementalRows::with_mode(problem, &values, extra_cutoff_row, cfg.row_mode);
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
        if frame.is_expired() || primal::is_cancelled(cancel) {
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

    while !frame.is_expired() && !primal::is_cancelled(cancel) {
        if best_viols == 0 {
            for _pass in 0..2 {
                for &col_id in &int_cols {
                    if frame.is_expired() || primal::is_cancelled(cancel) {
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
        let (halved, bump_cost) = inc_rows.bump_broken_weights(cfg.weight_cap.max(2));
        frame.record(clock::CounterFamily::Polish, bump_cost.max(1));
        if halved {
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
                if !scores.movable.get(slot).copied().unwrap_or(false) {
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

    if primal::is_cancelled(cancel) {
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

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};

    use crate::primal::{self, jump};

    #[test]
    fn feasibility_jump_and_breakout_find_feasible_points() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        b.add_row(row::Row::at_least(
            vec![(x, 1), (y, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x, 2), (y, 3)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut frame = clk.push_frame(100_000);
        let mut rng = clock::DeterministicRng::new(7, 0, 0, clock::WorkerId::MAIN);
        let j_req = jump::JumpRequest::new(
            &problem,
            level::Id::new(0),
            &[],
            &[0, 0],
            jump::JumpConfig::default(),
        );
        let j_out = jump::FeasibilityJump::new().run(&j_req, &mut rng, &mut frame);
        assert!(matches!(j_out, primal::LpFreeOutcome::Candidate(_)));
        let b_req = jump::BreakoutRequest::new(&problem, level::Id::new(0), &[], &[0, 0]);
        let b_out = jump::Breakout::new().run(&b_req, &mut rng, &mut frame);
        assert!(matches!(b_out, primal::LpFreeOutcome::Candidate(_)));
    }
}
