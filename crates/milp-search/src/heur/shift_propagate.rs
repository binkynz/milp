//! LP-free shift-and-propagate primal feasibility heuristic with exact bound propagation.
//!
//! # References
//!
//! - Timo Berthold, Gregor Hendel (2015). Shift-and-propagate. Journal of Heuristics 21(1):73-106.

mod state {
    //! Shift-and-propagate primal heuristic.
    //!
    //! # References
    //!
    //! - Timo Berthold, Gregor Hendel (2015). Shift-and-propagate. Journal of Heuristics 21(1):73-106.

    use milp_core::lp::propagation::activity;
    use milp_core::model::{column, problem, row};
    use milp_core::space::point;
    use milp_simplex::row as engine_row;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Start {
        LpNearest,
        LpFloor,
        Lock,
        Zero,
        LpConfidence,
        LpCeil,
    }

    fn compute_locks(problem: &problem::MipProblem) -> Vec<(u32, u32)> {
        let mut locks = vec![(0_u32, 0_u32); problem.columns().len()];
        for (_, row) in problem.rows().iter() {
            let (has_lower, has_upper) = match row.range() {
                engine_row::Range::Equal(_) | engine_row::Range::Between(_) => (true, true),
                engine_row::Range::AtLeast(_) => (true, false),
                engine_row::Range::AtMost(_) => (false, true),
            };
            for (col, coeff) in row.terms() {
                if *coeff == 0 {
                    continue;
                }
                if let Some((down, up)) = locks.get_mut(col.slot()) {
                    if *coeff > 0 {
                        if has_lower {
                            *down = down.saturating_add(1);
                        }
                        if has_upper {
                            *up = up.saturating_add(1);
                        }
                    } else {
                        if has_upper {
                            *down = down.saturating_add(1);
                        }
                        if has_lower {
                            *up = up.saturating_add(1);
                        }
                    }
                }
            }
        }
        locks
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum RowIntegrality {
        PureInteger,
        Mixed,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum RowViolation {
        Satisfied,
        Violated,
    }

    #[derive(Clone, Copy, Debug)]
    struct RowInfo {
        lower: Option<i128>,
        upper: Option<i128>,
        activity: i128,
        integrality: RowIntegrality,
        state: RowViolation,
    }

    impl RowInfo {
        fn violation(&self, activity: i128) -> i128 {
            let low = self
                .lower
                .map_or(0, |lo| lo.saturating_sub(activity).max(0));
            let high = self
                .upper
                .map_or(0, |hi| activity.saturating_sub(hi).max(0));
            low.saturating_add(high)
        }
    }

    pub(super) struct WorkState {
        values: Vec<i128>,
        integers: Vec<column::Id>,
        rows: Vec<RowInfo>,
        col_violated: Vec<u32>,
        start: Start,
        starts: super::StartSet,
    }

    impl WorkState {
        const SAFE_BOUND: i128 = ((1_i128 << 63) - 1) / 4;

        pub(super) fn new(
            problem: &problem::MipProblem,
            activities: &activity::Activities<'_>,
            lp_values: &[f64],
            costs: &[i64],
            start: Start,
            starts: super::StartSet,
        ) -> Option<WorkState> {
            let ncols = problem.columns().len();
            let locks = (start == Start::Lock).then(|| compute_locks(problem));
            let mut values = Vec::with_capacity(ncols);
            let mut integers = Vec::new();
            for (id, col) in problem.columns().iter() {
                let (lo, hi) = activities.range(id)?;
                let raw = match start {
                    Start::LpNearest | Start::LpConfidence => {
                        let v = lp_values.get(id.slot()).copied().unwrap_or(0.0);
                        WorkState::round_f64(v, lo, hi)
                    }
                    Start::LpFloor => {
                        let v = lp_values.get(id.slot()).copied().unwrap_or(0.0);
                        WorkState::round_f64(v.floor(), lo, hi)
                    }
                    Start::Lock => {
                        let (down_locks, up_locks) = locks
                            .as_ref()
                            .and_then(|table| table.get(id.slot()).copied())
                            .unwrap_or((0, 0));
                        let cost = costs.get(id.slot()).copied().unwrap_or(0);
                        let v = lp_values.get(id.slot()).copied().unwrap_or(0.0);
                        let wide = hi.saturating_sub(lo) > 1_000_000;
                        if down_locks < up_locks {
                            if wide {
                                WorkState::round_f64(v.floor(), lo, hi)
                            } else {
                                lo.clamp(-WorkState::SAFE_BOUND, WorkState::SAFE_BOUND)
                            }
                        } else if up_locks < down_locks {
                            if wide {
                                WorkState::round_f64(v.ceil(), lo, hi)
                            } else {
                                hi.clamp(-WorkState::SAFE_BOUND, WorkState::SAFE_BOUND)
                            }
                        } else if cost > 0 && !wide {
                            lo.clamp(-WorkState::SAFE_BOUND, WorkState::SAFE_BOUND)
                        } else if cost < 0 && !wide {
                            hi.clamp(-WorkState::SAFE_BOUND, WorkState::SAFE_BOUND)
                        } else {
                            WorkState::round_f64(v, lo, hi)
                        }
                    }
                    Start::Zero => 0_i128.clamp(lo, hi),
                    Start::LpCeil => {
                        let v = lp_values.get(id.slot()).copied().unwrap_or(0.0);
                        let shifted = match v.is_finite() && (v - v.floor()) > 0.05 {
                            true => v.ceil(),
                            false => v.floor(),
                        };
                        WorkState::round_f64(shifted, lo, hi)
                    }
                };
                values.push(raw);
                if col.integrality() == column::Integrality::Integer {
                    integers.push(id);
                }
            }

            let mut rows = Vec::with_capacity(problem.rows().len());
            let mut col_violated = vec![0_u32; ncols];
            for (_, listed) in problem.rows().iter() {
                let (lower, upper) = match listed.range() {
                    engine_row::Range::Equal(v) => (Some(i128::from(v)), Some(i128::from(v))),
                    engine_row::Range::AtLeast(v) => (Some(i128::from(v)), None),
                    engine_row::Range::AtMost(v) => (None, Some(i128::from(v))),
                    engine_row::Range::Between(b) => {
                        (Some(i128::from(b.lower())), Some(i128::from(b.upper())))
                    }
                };
                let mut integrality = RowIntegrality::PureInteger;
                let mut act = 0_i128;
                for (col, coeff) in listed.terms() {
                    if problem
                        .columns()
                        .get(*col)
                        .is_none_or(|c| c.integrality() != column::Integrality::Integer)
                    {
                        integrality = RowIntegrality::Mixed;
                    }
                    let val = values.get(col.slot()).copied().unwrap_or(0);
                    act = act.saturating_add(i128::from(*coeff).saturating_mul(val));
                }
                let mut info = RowInfo {
                    lower,
                    upper,
                    activity: act,
                    integrality,
                    state: RowViolation::Satisfied,
                };
                if info.violation(act) > 0 {
                    info.state = RowViolation::Violated;
                    for (col, _) in listed.terms() {
                        if let Some(cnt) = col_violated.get_mut(col.slot()) {
                            *cnt = cnt.saturating_add(1);
                        }
                    }
                }
                rows.push(info);
            }

            Some(WorkState {
                values,
                integers,
                rows,
                col_violated,
                start,
                starts,
            })
        }

        pub(super) fn value(&self, slot: usize) -> i128 {
            self.values.get(slot).copied().unwrap_or(0)
        }

        pub(super) fn violated_rows(&self) -> usize {
            self.rows
                .iter()
                .filter(|row| row.state == RowViolation::Violated)
                .count()
        }

        pub(super) fn select(
            &self,
            activities: &activity::Activities<'_>,
            lp_values: &[f64],
        ) -> Option<column::Id> {
            let mut best: Option<(u32, f64, i128, column::Id)> = None;
            for &id in &self.integers {
                let Some((lo, hi)) = activities.range(id) else {
                    continue;
                };
                if lo >= hi {
                    continue;
                }
                let viols = self.col_violated.get(id.slot()).copied().unwrap_or(0);
                let lp = lp_values.get(id.slot()).copied().unwrap_or(0.0);
                let frac = (lp - lp.round()).abs();
                let width = hi.saturating_sub(lo);
                let better = match best {
                    None => true,
                    Some((b_viols, b_frac, b_width, b_id)) => {
                        if self.start == Start::LpConfidence {
                            // Lock most-integral LP columns first, breaking ties by violated rows.
                            b_frac
                                .total_cmp(&frac)
                                .then_with(|| viols.cmp(&b_viols))
                                .then_with(|| b_width.cmp(&width))
                                .then_with(|| b_id.cmp(&id))
                                .is_gt()
                        } else if viols != b_viols {
                            viols > b_viols
                        } else if viols > 0 {
                            frac.total_cmp(&b_frac)
                                .then_with(|| b_width.cmp(&width))
                                .then_with(|| b_id.cmp(&id))
                                .is_gt()
                        } else {
                            b_frac
                                .total_cmp(&frac)
                                .then_with(|| b_width.cmp(&width))
                                .then_with(|| b_id.cmp(&id))
                                .is_gt()
                        }
                    }
                };
                if better {
                    best = Some((viols, frac, width, id));
                }
            }

            best.map(|(_, _, _, id)| id)
        }

        pub(super) fn candidates(
            &self,
            id: column::Id,
            (lo, hi): (i128, i128),
            lp_values: &[f64],
            activities: &activity::Activities<'_>,
        ) -> Vec<i128> {
            let mut out = Vec::with_capacity(8);
            let mut push = |v: i128| {
                let clamped = v.clamp(lo, hi);
                if clamped.abs() <= WorkState::SAFE_BOUND && !out.contains(&clamped) {
                    out.push(clamped);
                }
            };
            let cur = self.value(id.slot());
            push(cur);
            let lp = lp_values.get(id.slot()).copied().unwrap_or(0.0);
            if lp.is_finite() {
                push(WorkState::round_f64(lp.floor(), lo, hi));
                push(WorkState::round_f64(lp.ceil(), lo, hi));
            }
            push(lo);
            push(hi);

            let max_repaired = match self.starts {
                super::StartSet::Standard => 2_usize,
                super::StartSet::Extended => 6_usize,
            };
            let mut repaired = 0_usize;
            for &(row_slot, coeff) in activities.column(id) {
                if repaired >= max_repaired || coeff == 0 {
                    break;
                }
                let Some(row) = self.rows.get(row_slot) else {
                    continue;
                };
                if row.state != RowViolation::Violated {
                    continue;
                }
                let a = i128::from(coeff);
                let target_delta = if let Some(hi_rhs) = row.upper
                    && row.activity > hi_rhs
                {
                    hi_rhs.saturating_sub(row.activity)
                } else if let Some(lo_rhs) = row.lower
                    && row.activity < lo_rhs
                {
                    lo_rhs.saturating_sub(row.activity)
                } else {
                    continue;
                };
                let shift = WorkState::ceil_div_towards(target_delta, a);
                push(cur.saturating_add(shift));
                repaired = repaired.saturating_add(1);
            }

            out
        }

        pub(super) fn score_candidates(
            &self,
            id: column::Id,
            cands: &[i128],
            cost: i64,
            activities: &mut activity::Activities<'_>,
        ) -> Vec<i128> {
            let cur = self.value(id.slot());
            let incidence = activities.column(id);
            let mut scored: Vec<(i64, i128, i128, i128, i128)> = Vec::with_capacity(cands.len());
            for &val in cands {
                let delta = val.saturating_sub(cur);
                let mut d_count = 0_i64;
                let mut d_viol = 0_i128;
                for &(row_slot, coeff) in incidence {
                    let Some(row) = self.rows.get(row_slot) else {
                        continue;
                    };
                    let before = row.violation(row.activity);
                    let next_act = row
                        .activity
                        .saturating_add(i128::from(coeff).saturating_mul(delta));
                    let after = row.violation(next_act);
                    let diff = i64::from(after > 0) - i64::from(before > 0);
                    d_count = d_count.saturating_add(diff);
                    d_viol = d_viol.saturating_add(after.saturating_sub(before));
                }
                let d_obj = i128::from(cost).saturating_mul(delta);
                scored.push((d_count, d_viol, d_obj, delta.abs(), val));
            }
            let reads =
                u64::try_from(cands.len().saturating_mul(incidence.len())).unwrap_or(u64::MAX);
            activities.charge(reads);
            scored.sort_unstable();

            scored.into_iter().map(|(_, _, _, _, v)| v).collect()
        }

        pub(super) fn set_trailed(
            &mut self,
            slot: usize,
            next: i128,
            problem: &problem::MipProblem,
            activities: &activity::Activities<'_>,
            trail: &mut Vec<(usize, i128)>,
        ) {
            let prev = self.value(slot);
            if prev != next {
                trail.push((slot, prev));
                self.set_value(slot, next, problem, activities);
            }
        }

        pub(super) fn undo_trail(
            &mut self,
            target_len: usize,
            problem: &problem::MipProblem,
            activities: &activity::Activities<'_>,
            trail: &mut Vec<(usize, i128)>,
        ) {
            while trail.len() > target_len {
                if let Some((slot, prev)) = trail.pop() {
                    self.set_value(slot, prev, problem, activities);
                }
            }
        }

        fn set_value(
            &mut self,
            slot: usize,
            next: i128,
            problem: &problem::MipProblem,
            activities: &activity::Activities<'_>,
        ) {
            let prev = self.value(slot);
            if prev == next {
                return;
            }
            if let Some(entry) = self.values.get_mut(slot) {
                *entry = next;
            }
            let delta = next.saturating_sub(prev);
            let Ok(col_u32) = u32::try_from(slot) else {
                return;
            };
            let col_id = column::Id::new(col_u32);
            for &(row_slot, coeff) in activities.column(col_id) {
                let Some(row_info) = self.rows.get_mut(row_slot) else {
                    continue;
                };
                let was = row_info.state;
                row_info.activity = row_info
                    .activity
                    .saturating_add(i128::from(coeff).saturating_mul(delta));
                let now = match row_info.violation(row_info.activity) > 0 {
                    true => RowViolation::Violated,
                    false => RowViolation::Satisfied,
                };
                row_info.state = now;
                if was != now
                    && let Ok(row_u32) = u32::try_from(row_slot)
                    && let Some(listed) = problem.rows().get(row::Id::new(row_u32))
                {
                    for (col, _) in listed.terms() {
                        if let Some(cnt) = self.col_violated.get_mut(col.slot()) {
                            *cnt = match now {
                                RowViolation::Violated => cnt.saturating_add(1),
                                RowViolation::Satisfied => cnt.saturating_sub(1),
                            };
                        }
                    }
                }
            }
        }

        pub(super) fn build_point(
            &self,
            problem: &problem::MipProblem,
            activities: &activity::Activities<'_>,
        ) -> Option<point::Point> {
            for &id in &self.integers {
                let (lo, hi) = activities.range(id)?;
                if lo != hi {
                    return None;
                }
            }
            if self.rows.iter().any(|row| {
                row.integrality == RowIntegrality::PureInteger
                    && row.state == RowViolation::Violated
            }) {
                return None;
            }
            let mut out = Vec::with_capacity(problem.columns().len());
            for (id, col) in problem.columns().iter() {
                let val = match col.integrality() {
                    column::Integrality::Integer => {
                        let (lo, _) = activities.range(id)?;
                        i64::try_from(lo).ok()?
                    }
                    column::Integrality::Continuous => {
                        let (lo, hi) = activities.range(id)?;
                        let clamped = self.value(id.slot()).clamp(lo, hi);
                        i64::try_from(clamped).ok()?
                    }
                };
                out.push(val);
            }

            Some(point::Point::new(out))
        }

        fn round_f64(value: f64, lo: i128, hi: i128) -> i128 {
            if !value.is_finite() {
                return 0_i128.clamp(lo, hi);
            }
            let rounded = value.round();
            if rounded <= i64::MIN as f64 {
                lo
            } else if rounded >= i64::MAX as f64 {
                hi
            } else {
                i128::from(rounded as i64).clamp(lo, hi)
            }
        }

        fn ceil_div_towards(target: i128, coeff: i128) -> i128 {
            if coeff == 0 {
                return 0;
            }
            let Some(q) = target.checked_div(coeff) else {
                return i128::MAX;
            };
            let r = target.checked_rem(coeff).unwrap_or(0);
            if r == 0 {
                return q;
            }
            if (target > 0) == (coeff > 0) {
                q.saturating_add(1)
            } else {
                q.saturating_sub(1)
            }
        }
    }
}

use milp_core::lp::propagation::activity;
use milp_core::model::{column, level, problem};
use milp_core::space::point;

/// Which start set and candidate-repair width [`ShiftPropagate`] runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StartSet {
    /// Standard four-start pass (`LpNearest`, `Zero`, `LpConfidence`, `LpCeil`).
    #[default]
    Standard,
    /// Extended six-start pass adding `Lock` and `LpFloor` with wider repair shifts.
    Extended,
}

/// Result of running [`ShiftPropagate::run`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    /// Candidate integer point satisfying all pure-integer constraints, if found.
    pub point: Option<point::Point>,
    /// Deterministic entry reads consumed during propagation and scoring.
    pub touched: u64,
}

impl Outcome {
    fn none(touched: u64) -> Outcome {
        Outcome {
            point: None,
            touched,
        }
    }
}

/// LP-free shift-and-propagate primal feasibility heuristic.
///
/// Starting from an LP-rounded vector (and, if needed, zero/bound-clamped, LP-ceil, and upper
/// fallbacks), iteratively selects the unfixed integer column appearing in the most violated rows,
/// shifts it to the minimum-violation value within its active interval, and propagates implied
/// bounds with bounded backtracking.
#[derive(Clone, Copy, Debug)]
pub struct ShiftPropagate<'a> {
    problem: &'a problem::MipProblem,
    level: level::Id,
}

impl<'a> ShiftPropagate<'a> {
    const MAX_BACKTRACKS: u32 = 16;

    /// Creates a shift-and-propagate runner over `problem` targeting `level`.
    pub fn new(problem: &'a problem::MipProblem, level: level::Id) -> ShiftPropagate<'a> {
        ShiftPropagate { problem, level }
    }

    /// Runs shift-and-propagate over active `bounds` and LP relaxation `lp_values` within `limit`
    /// touched entries using [`StartSet::Standard`].
    ///
    /// Returns the first candidate integer point whose pure-integer constraints hold.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "convenience entry point exercised in unit tests and standard callers"
        )
    )]
    pub fn run(&self, bounds: &[(i64, i64)], lp_values: &[f64], limit: u64) -> Outcome {
        self.run_with_set(bounds, lp_values, limit, StartSet::Standard)
    }

    /// Runs shift-and-propagate over active `bounds` and LP relaxation `lp_values` within `limit`
    /// touched entries using the configured `starts` set.
    ///
    /// Returns the first candidate integer point whose pure-integer constraints hold.
    pub fn run_with_set(
        &self,
        bounds: &[(i64, i64)],
        lp_values: &[f64],
        limit: u64,
        starts: StartSet,
    ) -> Outcome {
        let ncols = self.problem.columns().len();
        if bounds.len() != ncols || lp_values.len() != ncols || limit == 0 {
            return Outcome::none(0);
        }
        let costs = self.costs();
        let mut total_touched = 0_u64;
        let share_1_4 = (limit / 4).max(1);
        let share_2_5 = u64::try_from(u128::from(limit) * 2 / 5)
            .unwrap_or(limit)
            .max(1);
        let share_3_5 = u64::try_from(u128::from(limit) * 3 / 5)
            .unwrap_or(limit)
            .max(1);
        let standard = [
            (state::Start::LpNearest, share_2_5, 0_usize),
            (state::Start::Zero, share_3_5, 4_usize),
            (state::Start::LpConfidence, share_2_5, 4_usize),
            (state::Start::LpCeil, limit, 0_usize),
        ];
        let extended = [
            (state::Start::LpNearest, share_1_4, 0_usize),
            (state::Start::Lock, share_1_4, 2_usize),
            (state::Start::LpFloor, share_1_4, 2_usize),
            (state::Start::Zero, share_1_4, 4_usize),
            (state::Start::LpConfidence, share_1_4, 4_usize),
            (state::Start::LpCeil, limit, 0_usize),
        ];
        let plan: &[(state::Start, u64, usize)] = match starts {
            StartSet::Standard => &standard,
            StartSet::Extended => &extended,
        };
        let mut best_viols: Option<usize> = None;
        for &(start, share, max_stack) in plan {
            let left = limit.saturating_sub(total_touched);
            if left == 0 {
                break;
            }
            let cap = share.min(left);
            let (result, initial_viols) = self.pass(
                bounds,
                lp_values,
                &costs,
                start,
                cap,
                PassConfig {
                    max_stack,
                    best_viols,
                    starts,
                },
            );
            if let Some(viols) = initial_viols {
                best_viols = Some(best_viols.map_or(viols, |prev| prev.min(viols)));
            }
            total_touched = total_touched.saturating_add(result.touched);
            if result.point.is_some() {
                return Outcome {
                    point: result.point,
                    touched: total_touched,
                };
            }
        }

        Outcome::none(total_touched)
    }

    fn costs(&self) -> Vec<i64> {
        let mut costs = vec![0_i64; self.problem.columns().len()];
        if let Some(listed) = self.problem.objectives().level(self.level)
            && let Some(obj) = self.problem.objectives().objective(listed.objective())
        {
            for (col, coeff) in obj.terms() {
                if let Some(slot) = costs.get_mut(col.slot()) {
                    *slot = *coeff;
                }
            }
        }
        costs
    }

    fn pass(
        &self,
        bounds: &[(i64, i64)],
        lp_values: &[f64],
        costs: &[i64],
        start: state::Start,
        limit: u64,
        config: PassConfig,
    ) -> (Outcome, Option<usize>) {
        let max_stack = config.max_stack;
        let mut activities = activity::Activities::new(self.problem, &[], &[]);
        for (slot, (lo, hi)) in bounds.iter().enumerate() {
            let Ok(col_u32) = u32::try_from(slot) else {
                return (Outcome::none(activities.touched()), None);
            };
            let id = column::Id::new(col_u32);
            if activities.place(id, (i128::from(*lo), i128::from(*hi))) != activity::Verdict::Holds
            {
                return (Outcome::none(activities.touched()), None);
            }
        }
        if activities.propagate(limit) != activity::Verdict::Holds {
            return (Outcome::none(activities.touched()), None);
        }
        let Some(mut work) = state::WorkState::new(
            self.problem,
            &activities,
            lp_values,
            costs,
            start,
            config.starts,
        ) else {
            return (Outcome::none(activities.touched()), None);
        };
        let initial_viols = work.violated_rows();
        let slack_mult = match config.starts {
            StartSet::Standard => 2_usize,
            StartSet::Extended => 4_usize,
        };
        let protected = matches!(
            start,
            state::Start::LpConfidence | state::Start::LpFloor | state::Start::Lock
        );
        if let Some(best) = config.best_viols
            && !protected
            && best > 0
            && initial_viols > best.saturating_mul(slack_mult)
        {
            return (Outcome::none(activities.touched()), Some(initial_viols));
        }

        let mut stack: Vec<Frame> = Vec::new();
        let mut trail: Vec<(usize, i128)> = Vec::new();
        let mut backtracks = 0_u32;
        let mut pending: Option<(column::Id, Vec<i128>)> = None;
        while activities.touched() < limit {
            let (chosen, mut cands) = match pending.take() {
                Some(next) => next,
                None => {
                    let Some(chosen) = work.select(&activities, lp_values) else {
                        break;
                    };
                    let Some((lo, hi)) = activities.range(chosen) else {
                        return (Outcome::none(activities.touched()), Some(initial_viols));
                    };
                    let raw = work.candidates(chosen, (lo, hi), lp_values, &activities);
                    let cost = costs.get(chosen.slot()).copied().unwrap_or(0);
                    let mut scored = work.score_candidates(chosen, &raw, cost, &mut activities);
                    scored.reverse();
                    (chosen, scored)
                }
            };

            let mut fixed = false;
            while let Some(value) = cands.pop() {
                let mark = activities.mark();
                let trail_len = trail.len();
                match activities.fix(chosen, value, limit) {
                    activity::Verdict::Holds => {
                        work.set_trailed(
                            chosen.slot(),
                            value,
                            self.problem,
                            &activities,
                            &mut trail,
                        );
                        let changed: Vec<column::Id> =
                            activities.changes(mark).map(|(col, _)| col).collect();
                        for col in changed {
                            if let Some((nl, nu)) = activities.range(col) {
                                let cur = work.value(col.slot());
                                let clamped = cur.clamp(nl, nu);
                                if clamped != cur {
                                    work.set_trailed(
                                        col.slot(),
                                        clamped,
                                        self.problem,
                                        &activities,
                                        &mut trail,
                                    );
                                }
                            }
                        }
                        if !cands.is_empty() && stack.len() < max_stack {
                            stack.push(Frame {
                                column: chosen,
                                mark,
                                trail_len,
                                remaining: cands,
                            });
                        }
                        fixed = true;
                        break;
                    }
                    activity::Verdict::Empty => {
                        activities.undo(mark);
                        backtracks = backtracks.saturating_add(1);
                        if backtracks > ShiftPropagate::MAX_BACKTRACKS {
                            return (Outcome::none(activities.touched()), Some(initial_viols));
                        }
                    }
                    activity::Verdict::Spent => {
                        return (Outcome::none(activities.touched()), Some(initial_viols));
                    }
                }
            }
            if !fixed {
                let Some(frame) = stack.pop() else {
                    return (Outcome::none(activities.touched()), Some(initial_viols));
                };
                activities.undo(frame.mark);
                work.undo_trail(frame.trail_len, self.problem, &activities, &mut trail);
                backtracks = backtracks.saturating_add(1);
                if backtracks > ShiftPropagate::MAX_BACKTRACKS {
                    return (Outcome::none(activities.touched()), Some(initial_viols));
                }
                pending = Some((frame.column, frame.remaining));
            }
        }

        (
            Outcome {
                point: work.build_point(self.problem, &activities),
                touched: activities.touched(),
            },
            Some(initial_viols),
        )
    }
}

#[derive(Clone, Copy)]
struct PassConfig {
    max_stack: usize,
    best_viols: Option<usize>,
    starts: StartSet,
}

struct Frame {
    column: column::Id,
    mark: activity::Mark,
    trail_len: usize,
    remaining: Vec<i128>,
}

#[cfg(test)]
mod tests {
    use milp_core::model::{builder, column, level, row};
    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::heur::shift_propagate;

    #[test]
    fn shift_and_propagate_repairs_infeasible_lp_rounding_to_feasible_point() {
        // 2 x0 + 3 x1 + 2 x2 >= 5, x0 + x1 + x2 <= 2, binary x0, x1, x2.
        // LP rounding (0, 0, 0) violates first row; shift-and-propagate finds x1=1, x0=1 or x2=1.
        let mut built = builder::Builder::new();
        let Ok(bin) = engine_column::Bounds::new(0, 1) else {
            return;
        };
        let Ok(x0) = built.column(bin, column::Integrality::Integer) else {
            return;
        };
        let Ok(x1) = built.column(bin, column::Integrality::Integer) else {
            return;
        };
        let Ok(x2) = built.column(bin, column::Integrality::Integer) else {
            return;
        };
        assert!(
            built
                .row(
                    vec![(x0, 2), (x1, 3), (x2, 2)],
                    engine_row::Range::AtLeast(5),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .is_ok()
        );
        assert!(
            built
                .row(
                    vec![(x0, 1), (x1, 1), (x2, 1)],
                    engine_row::Range::AtMost(2),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .is_ok()
        );
        let Ok(obj) = built.objective(vec![(x0, 4), (x1, 1), (x2, 2)]) else {
            return;
        };
        assert!(
            built
                .level(level::Level::new(
                    obj,
                    0,
                    None,
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .is_ok()
        );
        let problem = built.build();
        let outcome = shift_propagate::ShiftPropagate::new(&problem, level::Id::new(0)).run(
            &[(0, 1), (0, 1), (0, 1)],
            &[0.2, 0.4, 0.3],
            10_000,
        );
        assert!(outcome.point.is_some());
        if let Some(pt) = outcome.point {
            let v0 = pt.values().first().copied().unwrap_or(0);
            let v1 = pt.values().get(1).copied().unwrap_or(0);
            let v2 = pt.values().get(2).copied().unwrap_or(0);
            assert!(2 * v0 + 3 * v1 + 2 * v2 >= 5);
            assert!(v0 + v1 + v2 <= 2);
        }
    }
}
