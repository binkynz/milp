//! Weighted feasibility jump primal walk over exact integer activities and piecewise-linear moves.
//!
//! # References
//!
//! - Bjørnar Luteberget, Giorgio Sartor (2023). Feasibility Jump: an LP-free Lagrangian MIP heuristic. Mathematical Programming Computation 15(2):365-388.

pub mod landing {
    //! Exact piecewise-linear jump landing value calculation over integer variable bounds.
    //!
    //! # References
    //!
    //! - Bjørnar Luteberget, Giorgio Sartor (2023). Feasibility Jump: an LP-free Lagrangian MIP heuristic. Mathematical Programming Computation 15(2):365-388.

    use crate::heur::first::rows;
    use crate::heur::jump::{self, weighting};

    /// Optimal nonzero integer column shift minimizing the weighted sum of incident row violations.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Landing {
        shift: i128,
    }

    impl Landing {
        /// Computes the optimal nonzero jump shift for `column` from `value` inside `(lower, upper)`,
        /// returning `None` when the bounds admit no other value.
        pub fn of(
            rows: &rows::Rows,
            column: usize,
            value: i64,
            bounds: (i64, i64),
            activities: &[Option<i128>],
            weighting: &weighting::Weighting,
        ) -> Option<Landing> {
            Landing::of_biased(rows, column, value, bounds, activities, weighting, None)
        }

        /// Like [`Landing::of`], breaking exact weighted-violation ties using optional
        /// `(objective_cost, lp_value)` preference before falling back to minimum shift magnitude.
        pub fn of_biased(
            rows: &rows::Rows,
            column: usize,
            value: i64,
            (lower, upper): (i64, i64),
            activities: &[Option<i128>],
            weighting: &weighting::Weighting,
            bias: Option<(i64, f64)>,
        ) -> Option<Landing> {
            let (least, most) = (
                i128::from(lower) - i128::from(value),
                i128::from(upper) - i128::from(value),
            );
            if least > most || (least == 0 && most == 0) {
                return None;
            }
            // Each piece's weighted start and slope, and where it begins or ends inside the box.
            let mut start = 0_i128;
            let mut slope = 0_i128;
            let mut events: Vec<(i128, i128, i128)> = Vec::new();
            let mut candidates: Vec<i128> = vec![least, most, -1, 1];
            for (row, coefficient) in rows.column(column) {
                let activity = activities.get(*row).copied().flatten();
                let Some(piece) = weighting::Weighting::piece(rows, *row, activity, *coefficient)
                else {
                    continue;
                };
                let weight = i128::from(weighting.weight(*row));
                let weighed = |segment: jump::Segment| {
                    (
                        weight.saturating_mul(segment.start()),
                        weight.saturating_mul(segment.slope()),
                    )
                };
                if let Some(left) = piece.left() {
                    let (begin, rise) = weighed(left);
                    let end = left.end();
                    // On the left piece from the box's least shift up to `end` less one.
                    if least < end {
                        start = start.saturating_add(begin);
                        slope = slope.saturating_add(rise);
                        if end <= most {
                            events.push((end, begin.saturating_neg(), rise.saturating_neg()));
                        }
                    }
                    candidates.extend([end.saturating_sub(1), end]);
                }
                if let Some(right) = piece.right() {
                    let (begin, rise) = weighed(right);
                    let end = right.end();
                    // On the right piece from `end` plus one on.
                    if least > end {
                        start = start.saturating_add(begin);
                        slope = slope.saturating_add(rise);
                    } else if end < most {
                        events.push((end.saturating_add(1), begin, rise));
                    }
                    candidates.extend([end, end.saturating_add(1)]);
                }
            }
            events.sort_unstable();
            candidates.retain(|shift| *shift != 0 && least <= *shift && *shift <= most);
            candidates.sort_unstable();
            candidates.dedup();

            let mut best: Option<(i128, i128)> = None;
            let mut next = events.iter().peekable();
            for shift in candidates {
                while let Some((at, begin, rise)) = next.peek().copied() {
                    if *at > shift {
                        break;
                    }
                    start = start.saturating_add(*begin);
                    slope = slope.saturating_add(*rise);
                    next.next();
                }
                let summed = start.saturating_add(slope.saturating_mul(shift));
                let better = best.is_none_or(|(held, at)| {
                    if summed != held {
                        return summed < held;
                    }
                    if let Some((cost, lp_val)) = bias {
                        let shift_cost = i128::from(cost).saturating_mul(shift);
                        let at_cost = i128::from(cost).saturating_mul(at);
                        if shift_cost != at_cost {
                            return shift_cost < at_cost;
                        }
                        if lp_val.is_finite() {
                            let shift_dist = (value as f64 + shift as f64 - lp_val).abs();
                            let at_dist = (value as f64 + at as f64 - lp_val).abs();
                            match shift_dist.total_cmp(&at_dist) {
                                std::cmp::Ordering::Less => return true,
                                std::cmp::Ordering::Greater => return false,
                                std::cmp::Ordering::Equal => {}
                            }
                        }
                    }
                    shift.abs() < at.abs() || (shift.abs() == at.abs() && shift < at)
                });
                if better {
                    best = Some((summed, shift));
                }
            }

            best.map(|(_, shift)| Landing { shift })
        }

        /// Returns the integer shift delta relative to the column's current value.
        pub fn shift(self) -> i128 {
            self.shift
        }

        /// Computes the saturating weighted violation reduction achieved by applying this shift.
        pub fn score(
            self,
            rows: &rows::Rows,
            column: usize,
            activities: &[Option<i128>],
            weighting: &weighting::Weighting,
        ) -> i128 {
            rows.column(column)
                .iter()
                .fold(0_i128, |score, (row, coefficient)| {
                    score.saturating_add(weighting::Weighting::saving(
                        rows,
                        *row,
                        weighting.weight(*row),
                        activities.get(*row).copied().flatten(),
                        (*coefficient, self.shift),
                    ))
                })
        }
    }
}
pub mod weighting {
    //! Feasibility-jump row weights and exact `i128` violation pricing.
    //!
    //! # References
    //!
    //! - Bjørnar Luteberget, Giorgio Sartor (2023). Feasibility Jump: an LP-free Lagrangian MIP heuristic. Mathematical Programming Computation 15(2):365-388.

    use crate::heur::first::rows;
    use crate::heur::jump;

    /// Per-row violation weights for the weighted feasibility jump walk, halving all weights whenever
    /// any row reaches `cap`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Weighting {
        weights: Vec<u64>,
        cap: u64,
    }

    impl Weighting {
        /// Maximum priced row violation (`2^96`); larger violations remain broken but unpriced.
        pub const LARGEST: i128 = 1 << 96;

        /// Initializes `rows` weights to `1` with halving threshold `cap.max(2)`.
        pub fn new(rows: usize, cap: u64) -> Weighting {
            Weighting {
                weights: vec![1; rows],
                cap: cap.max(2),
            }
        }

        /// Returns the current weight of `row`, or `0` if out of range.
        pub fn weight(&self, row: usize) -> u64 {
            self.weights.get(row).copied().unwrap_or(0)
        }

        /// Returns the full slice of row weights.
        pub fn weights(&self) -> &[u64] {
            &self.weights
        }

        /// Computes the exact distance of `activity` outside `row`'s sides, returning `None` if
        /// `activity` is missing, arithmetic overflows, or the violation exceeds [`Weighting::LARGEST`].
        pub fn violation(rows: &rows::Rows, row: usize, activity: Option<i128>) -> Option<i128> {
            let activity = activity?;
            let sides = rows.sides(row)?;
            let below = sides
                .lower()
                .map_or(Some(0), |lower| lower.checked_sub(activity))?;
            let above = sides
                .upper()
                .map_or(Some(0), |upper| activity.checked_sub(upper))?;
            let violation = below.max(above).max(0);

            (violation <= Weighting::LARGEST).then_some(violation)
        }

        /// Returns `weight * violation` for `row` at `activity`, or `0` when unpriced.
        pub fn term(&self, rows: &rows::Rows, row: usize, activity: Option<i128>) -> i128 {
            Weighting::violation(rows, row, activity).map_or(0, |violation| {
                i128::from(self.weight(row)).saturating_mul(violation)
            })
        }

        /// Computes the weighted violation reduction on `row` at `weight` when shifting a column with
        /// `coefficient` by `shift`.
        pub fn saving(
            rows: &rows::Rows,
            row: usize,
            weight: u64,
            activity: Option<i128>,
            (coefficient, shift): (i64, i128),
        ) -> i128 {
            let Some(now) = Weighting::violation(rows, row, activity) else {
                return 0;
            };
            let after = activity
                .and_then(|activity| {
                    activity.checked_add(i128::from(coefficient).checked_mul(shift)?)
                })
                .and_then(|moved| Weighting::violation(rows, row, Some(moved)))
                .unwrap_or(Weighting::LARGEST);
            let weight = i128::from(weight);

            weight
                .saturating_mul(now)
                .saturating_sub(weight.saturating_mul(after))
        }

        /// Builds the piecewise-linear violation [`jump::Piece`] for `row` along `coefficient`,
        /// returning `None` when `row` is unpriced.
        pub fn piece(
            rows: &rows::Rows,
            row: usize,
            activity: Option<i128>,
            coefficient: i64,
        ) -> Option<jump::Piece> {
            Weighting::violation(rows, row, activity)?;

            jump::Piece::of(activity?, rows.sides(row)?, i128::from(coefficient))
        }

        /// Increments `row`'s weight by `1`, halving all weights (rounded up, minimum `1`) and
        /// returning `true` if `cap` was reached.
        pub fn bump(&mut self, row: usize) -> bool {
            let Some(weight) = self.weights.get_mut(row) else {
                return false;
            };
            *weight = weight.saturating_add(1);
            if *weight < self.cap {
                return false;
            }
            for weight in self.weights.iter_mut() {
                *weight = weight.div_ceil(2).max(1);
            }

            true
        }
    }
}

mod stepping {
    //! Weighted feasibility jump stepping, local-minimum escape, and Heuristic driver.
    //!
    //! # References
    //!
    //! - Bjørnar Luteberget, Giorgio Sartor (2023). Feasibility Jump: an LP-free Lagrangian MIP heuristic. Mathematical Programming Computation 15(2):365-388.

    use std::sync::Arc;

    use milp_core::control::{tally, work};
    use milp_core::model::column;
    use milp_core::space::point;

    use crate::heur::first;
    use crate::heur::jump::{self, landing, weighting};
    use crate::heur::{self, candidate};

    impl jump::Jump {
        /// Runs this walk to completion within its configured entry limits without a portfolio view,
        /// returning `(candidate_point, broken_rows_count, entries_read)`.
        pub fn run_to_end(&mut self) -> (Option<point::Point>, usize, u64) {
            self.run_paced(|_| false)
        }

        /// Runs this walk to completion while invoking `stop(delta_entries)` whenever at least one
        /// work grain of entries has been read since the last check; halts early when `stop` returns
        /// `true`.
        pub fn run_paced(
            &mut self,
            mut stop: impl FnMut(u64) -> bool,
        ) -> (Option<point::Point>, usize, u64) {
            let integers = self
                .spec
                .rows
                .integrality()
                .contains(&column::Integrality::Integer);
            if !integers || self.spec.rows.emptied() {
                return (None, usize::MAX, 1);
            }
            let mut read = 0_u64;
            let mut checked = 0_u64;
            let mut halted = false;
            loop {
                let spent = self.progress.read.saturating_add(read);
                let delta = read.saturating_sub(checked);
                if delta > 0 && self.spec.weights.polish(delta) >= self.spec.grain {
                    checked = read;
                    halted = stop(delta);
                }
                let moving = self.state.phase == jump::Phase::Moving;
                let idle =
                    moving && spent.saturating_sub(self.progress.fallen) >= self.spec.limits.idle;
                let feasible_done = moving && self.state.standing.broken().is_empty();
                if halted || spent >= self.spec.limits.total || idle || feasible_done {
                    let mut total_read = spent.max(1);
                    if feasible_done {
                        let room = self.spec.limits.total.saturating_sub(spent).min(64_000);
                        let (_, polished_read) = self.polish_phase_two(room);
                        total_read = total_read.saturating_add(polished_read);
                    }
                    self.progress.read = total_read;
                    if matches!(self.state.phase, jump::Phase::Rows(_)) {
                        return (None, usize::MAX, total_read);
                    }
                    if self.state.standing.broken().is_empty() {
                        return (
                            Some(point::Point::new(self.state.standing.values().to_vec())),
                            0,
                            total_read,
                        );
                    }
                    let (broken, values) = match &self.progress.best {
                        Some(best) if best.broken <= self.state.standing.broken().len() => {
                            (best.broken, best.values.clone())
                        }
                        _ => (
                            self.state.standing.broken().len(),
                            self.state.standing.values().to_vec(),
                        ),
                    };
                    return (Some(point::Point::new(values)), broken, total_read);
                }
                read = read.saturating_add(match self.state.phase {
                    jump::Phase::Rows(row) if row < self.spec.rows.len() => {
                        self.state.phase = jump::Phase::Rows(row.saturating_add(1));
                        let rows = Arc::clone(&self.spec.rows);
                        self.state.standing.read(&rows, &self.state.weighting, row)
                    }
                    jump::Phase::Rows(_) => {
                        self.state.phase = jump::Phase::Columns(0);
                        0
                    }
                    jump::Phase::Columns(column) if column < self.spec.rows.boxes().len() => {
                        self.state.phase = jump::Phase::Columns(column.saturating_add(1));
                        self.land(column)
                    }
                    jump::Phase::Columns(_) => {
                        self.state.phase = jump::Phase::Moving;
                        self.progress.reference = self.state.standing.penalty();
                        self.progress.lowest = self.progress.reference;
                        self.progress.fallen = spent;
                        self.progress.best = Some(jump::BestPoint {
                            broken: self.state.standing.broken().len(),
                            values: self.state.standing.values().to_vec(),
                        });
                        1
                    }
                    jump::Phase::Moving => self.step(spent),
                });
            }
        }

        fn bought(&self) -> u64 {
            (self.spec.grain.get().saturating_mul(64)
                / u64::from(self.spec.weights.polish_per_64.max(1)))
            .max(1)
        }

        fn charge(&mut self, meter: &mut work::Meter, entries: u64) {
            self.progress.read = self.progress.read.saturating_add(entries);
            meter.charge(
                self.spec.weights.polish(entries),
                tally::Tally::polished(entries),
            );
        }

        // A walk cut off before it read every row knows no row's standing, so claims nothing.
        fn done(&self) -> heur::Step<Vec<candidate::Candidate>> {
            if matches!(self.state.phase, jump::Phase::Rows(_)) {
                return heur::Step::Failed(heur::Failure::Unmet);
            }
            if self.state.standing.broken().is_empty() {
                let point = point::Point::new(self.state.standing.values().to_vec());
                return heur::Step::Done(vec![candidate::Candidate::Complete(point)]);
            }
            let values = match &self.progress.best {
                Some(best) if best.broken <= self.state.standing.broken().len() => {
                    best.values.clone()
                }
                _ => self.state.standing.values().to_vec(),
            };

            heur::Step::Done(vec![candidate::Candidate::Integral(point::Point::new(
                values,
            ))])
        }

        // The column's jump value and score found afresh; the entries read.
        pub(crate) fn land(&mut self, column: usize) -> u64 {
            let entries = u64::try_from(self.spec.rows.column(column).len()).unwrap_or(u64::MAX);
            let (Some(value), Some(sides)) = (
                self.state.standing.values().get(column).copied(),
                self.spec.rows.boxes().get(column).copied(),
            ) else {
                return 1;
            };
            let landing = landing::Landing::of(
                &self.spec.rows,
                column,
                value,
                sides,
                self.state.standing.activities(),
                &self.state.weighting,
            );
            let score = landing.map_or(0, |landing| {
                landing.score(
                    &self.spec.rows,
                    column,
                    self.state.standing.activities(),
                    &self.state.weighting,
                )
            });
            self.state.scores.set(column, landing, score);

            entries.saturating_mul(3).saturating_add(1)
        }

        // The column moved to its jump value: its rows' activities, and the score of every other
        // column of those rows; then its own jump value afresh. The entries read.
        pub(crate) fn jump(&mut self, column: usize) -> u64 {
            let (Some(landing), Some(value)) = (
                self.state.scores.landing(column),
                self.state.standing.values().get(column).copied(),
            ) else {
                return 1;
            };
            let shift = landing.shift();
            let Ok(moved) = i64::try_from(i128::from(value).saturating_add(shift)) else {
                self.state.scores.set(column, None, 0);
                return 1;
            };
            let rows = Arc::clone(&self.spec.rows);
            let mut read = 0_u64;
            for (row, coefficient) in rows.column(column) {
                let before = self.state.standing.activity(*row);
                let after = before.and_then(|activity| {
                    activity.checked_add(i128::from(*coefficient).checked_mul(shift)?)
                });
                let weight = self.state.weighting.weight(*row);
                for (other, entry) in rows.terms(*row) {
                    if *other == column {
                        continue;
                    }
                    let Some(theirs) = self.state.scores.landing(*other) else {
                        continue;
                    };
                    let moving = (*entry, theirs.shift());
                    let change = weighting::Weighting::saving(&rows, *row, weight, after, moving)
                        .saturating_sub(weighting::Weighting::saving(
                            &rows, *row, weight, before, moving,
                        ));
                    self.state.scores.add(*other, change);
                }
                self.state
                    .standing
                    .set(&rows, &self.state.weighting, *row, after);
                read = read.saturating_add(
                    u64::try_from(rows.terms(*row).len())
                        .unwrap_or(u64::MAX)
                        .saturating_mul(2),
                );
            }
            self.state.standing.place(column, moved);

            read.saturating_add(self.land(column))
        }

        // At a local minimum: one more on the weight of every broken row priced, the scores of their
        // columns with it, then the best move among the columns of one broken row drawn. The entries
        // read.
        fn escape(&mut self) -> u64 {
            let rows = Arc::clone(&self.spec.rows);
            let broken = self.state.standing.broken().members().to_vec();
            let mut read = 0_u64;
            let mut halved = false;
            for row in broken.iter().copied() {
                let activity = self.state.standing.activity(row);
                if weighting::Weighting::violation(&rows, row, activity).is_none() {
                    continue;
                }
                halved = self.state.weighting.bump(row) || halved;
                read =
                    read.saturating_add(u64::try_from(rows.terms(row).len()).unwrap_or(u64::MAX));
                if halved {
                    continue;
                }
                self.state.standing.bumped(&rows, row);
                for (other, entry) in rows.terms(row) {
                    if let Some(theirs) = self.state.scores.landing(*other) {
                        let change = weighting::Weighting::saving(
                            &rows,
                            row,
                            1,
                            activity,
                            (*entry, theirs.shift()),
                        );
                        self.state.scores.add(*other, change);
                    }
                }
            }
            // Halved weights leave every score stale: each is read again at its jump value.
            if halved {
                read =
                    read.saturating_add(self.state.standing.reprice(&rows, &self.state.weighting));
                for column in 0..rows.boxes().len() {
                    let score = self.state.scores.landing(column).map_or(0, |landing| {
                        landing.score(
                            &rows,
                            column,
                            self.state.standing.activities(),
                            &self.state.weighting,
                        )
                    });
                    self.state
                        .scores
                        .set(column, self.state.scores.landing(column), score);
                }
                read = read.saturating_add(rows.nonzeros());
            }
            let drawn = self
                .state
                .draw
                .below(u64::try_from(broken.len()).unwrap_or(u64::MAX))
                .and_then(|place| broken.get(usize::try_from(place).ok()?).copied());
            let Some(row) = drawn else {
                return read.max(1);
            };
            let mut best: Option<(i128, usize)> = None;
            for (column, _) in rows.terms(row) {
                read = read.saturating_add(self.land(*column));
                if self.state.scores.landing(*column).is_none() {
                    continue;
                }
                let score = self.state.scores.score(*column);
                if best.is_none_or(|(held, at)| score > held || (score == held && *column < at)) {
                    best = Some((score, *column));
                }
            }
            let moved = best.map_or(0, |(_, column)| self.jump(column));

            read.saturating_add(moved).max(1)
        }

        // Phase-II-only feasible objective polish: runs strictly after `broken == 0` is reached,
        // preserving exact feasibility across every incident constraint and variable box.
        pub(crate) fn polish_phase_two(&mut self, cap: u64) -> (jump::PhaseTwoResult, u64) {
            let Some(costs) = self.spec.costs.as_ref().map(Arc::clone) else {
                return (jump::PhaseTwoResult::Unpolished, 0);
            };
            if !self.state.standing.broken().is_empty() || cap == 0 {
                return (jump::PhaseTwoResult::Unpolished, 0);
            }
            let rows = Arc::clone(&self.spec.rows);
            let ncols = rows.boxes().len();
            let mut read = 0_u64;
            let mut result = jump::PhaseTwoResult::Unpolished;

            for _pass in 0..2 {
                let mut improved_pass = false;
                for column in 0..ncols {
                    if read >= cap {
                        return (result, read);
                    }
                    let cost = costs.get(column).copied().unwrap_or(0);
                    if cost == 0 {
                        continue;
                    }
                    if rows.integrality().get(column).copied() != Some(column::Integrality::Integer)
                    {
                        continue;
                    }
                    let (Some(value), Some((lower, upper))) = (
                        self.state.standing.values().get(column).copied(),
                        rows.boxes().get(column).copied(),
                    ) else {
                        continue;
                    };
                    read = read.saturating_add(
                        u64::try_from(rows.column(column).len())
                            .unwrap_or(u64::MAX)
                            .saturating_add(1),
                    );
                    let mut min_shift = i128::from(lower) - i128::from(value);
                    let mut max_shift = i128::from(upper) - i128::from(value);
                    let mut valid = min_shift <= 0 && 0 <= max_shift;
                    if !valid {
                        continue;
                    }
                    for (row, coeff) in rows.column(column) {
                        if *coeff == 0 {
                            continue;
                        }
                        let Some(activity) = self.state.standing.activity(*row) else {
                            valid = false;
                            break;
                        };
                        let Some(sides) = rows.sides(*row) else {
                            valid = false;
                            break;
                        };
                        let Some(piece) = jump::Piece::of(activity, sides, i128::from(*coeff))
                        else {
                            valid = false;
                            break;
                        };
                        if let Some(left) = piece.left() {
                            min_shift = min_shift.max(left.end());
                        }
                        if let Some(right) = piece.right() {
                            max_shift = max_shift.min(right.end());
                        }
                        if min_shift > max_shift {
                            valid = false;
                            break;
                        }
                    }
                    if !valid {
                        continue;
                    }
                    let shift = if cost > 0 { min_shift } else { max_shift };
                    if (cost > 0 && shift >= 0) || (cost < 0 && shift <= 0) {
                        continue;
                    }
                    let Ok(moved) = i64::try_from(i128::from(value).saturating_add(shift)) else {
                        continue;
                    };
                    let mut new_activities = Vec::with_capacity(rows.column(column).len());
                    let mut ok = true;
                    for (row, coeff) in rows.column(column) {
                        let Some(before) = self.state.standing.activity(*row) else {
                            ok = false;
                            break;
                        };
                        let Some(after) = i128::from(*coeff)
                            .checked_mul(shift)
                            .and_then(|delta| before.checked_add(delta))
                        else {
                            ok = false;
                            break;
                        };
                        if rows.status(*row, Some(after)) != first::Status::Met {
                            ok = false;
                            break;
                        }
                        new_activities.push((*row, after));
                    }
                    if !ok {
                        continue;
                    }
                    self.state.standing.place(column, moved);
                    for (row, after) in new_activities {
                        self.state
                            .standing
                            .set(&rows, &self.state.weighting, row, Some(after));
                    }
                    improved_pass = true;
                    result = jump::PhaseTwoResult::Improved;
                }
                if !improved_pass {
                    break;
                }
            }

            (result, read)
        }

        // The best positive-score column among `<= sample` columns drawn from violated rows
        // (under `WalkFocus::ViolatedRow`), falling back to uniform positive-score sampling;
        // ties break by smaller column index.
        fn pick(&mut self) -> Option<usize> {
            let count = self.state.scores.good().len();
            if count == 0 {
                return None;
            }
            let sample = usize::try_from(self.spec.limits.sample.max(1)).unwrap_or(usize::MAX);
            if self.spec.focus == jump::WalkFocus::ViolatedRow
                && !self.state.standing.broken().is_empty()
                && count > sample
                && let Some(column) = self.pick_from_violated_row(sample)
            {
                return Some(column);
            }

            self.pick_uniform(sample)
        }

        fn pick_from_violated_row(&mut self, sample: usize) -> Option<usize> {
            let broken_len = self.state.standing.broken().len();
            let attempts = broken_len.min(4);
            for _ in 0..attempts {
                let place = self.state.draw.below(u64::try_from(broken_len).ok()?)?;
                let row = self
                    .state
                    .standing
                    .broken()
                    .get(usize::try_from(place).ok()?)?;
                let terms = self.spec.rows.terms(row);
                if terms.is_empty() {
                    continue;
                }
                let mut best: Option<(i128, usize)> = None;
                if terms.len() <= sample {
                    for (column, _) in terms {
                        best = self.better_good(best, *column);
                    }
                } else {
                    for _ in 0..sample {
                        let idx = self.state.draw.below(u64::try_from(terms.len()).ok()?)?;
                        let Some((column, _)) = terms.get(usize::try_from(idx).ok()?) else {
                            continue;
                        };
                        best = self.better_good(best, *column);
                    }
                }
                if let Some((_, column)) = best {
                    return Some(column);
                }
            }

            None
        }

        fn better_good(&self, best: Option<(i128, usize)>, column: usize) -> Option<(i128, usize)> {
            if self.state.scores.landing(column).is_none() {
                return best;
            }
            let score = self.state.scores.score(column);
            if score <= 0 {
                return best;
            }
            match best {
                Some((held, at)) if held > score || (held == score && at <= column) => best,
                _ => Some((score, column)),
            }
        }

        fn pick_uniform(&mut self, sample: usize) -> Option<usize> {
            let good = self.state.scores.good();
            let count = good.len();
            let drawn: Vec<usize> = match count <= sample {
                true => good.members().to_vec(),
                false => (0..sample)
                    .filter_map(|_| {
                        let place = self.state.draw.below(u64::try_from(count).ok()?)?;
                        self.state.scores.good().get(usize::try_from(place).ok()?)
                    })
                    .collect(),
            };

            drawn.into_iter().fold(None, |best: Option<usize>, column| {
                let Some(at) = best else {
                    return Some(column);
                };
                let (score, held) = (self.state.scores.score(column), self.state.scores.score(at));
                Some(match score > held || (score == held && column < at) {
                    true => column,
                    false => at,
                })
            })
        }

        // One move from `spent` entries read, the best point and the least penalty kept after it; the
        // entries read.
        fn step(&mut self, spent: u64) -> u64 {
            let mut read = match self.pick() {
                Some(column) => self.jump(column),
                None => self.escape(),
            };
            let broken = self.state.standing.broken().len();
            if self
                .progress
                .best
                .as_ref()
                .is_none_or(|held| broken < held.broken)
            {
                self.progress.best = Some(jump::BestPoint {
                    broken,
                    values: self.state.standing.values().to_vec(),
                });
                read = read
                    .saturating_add(u64::try_from(self.state.standing.values().len()).unwrap_or(0));
            }
            self.fell(spent.saturating_add(read));

            read
        }

        // The least penalty lowered by the one standing, and `at`, the entry count after the move, as
        // that of its last fall by a tenth.
        fn fell(&mut self, at: u64) {
            let penalty = self.state.standing.penalty();
            if penalty >= self.progress.lowest {
                return;
            }
            self.progress.lowest = penalty;
            if penalty.saturating_mul(10) <= self.progress.reference.saturating_mul(9) {
                self.progress.reference = penalty;
                self.progress.fallen = at;
            }
        }
    }

    impl heur::Heuristic for jump::Jump {
        fn id(&self) -> heur::Id {
            self.spec.id
        }

        fn when(&self) -> heur::Timing {
            heur::Timing::BeforeLp
        }

        fn purpose(&self) -> heur::Purpose {
            heur::Purpose::Start
        }

        fn advance(
            &mut self,
            _: &heur::View<'_>,
            meter: &mut work::Meter,
        ) -> heur::Step<Vec<candidate::Candidate>> {
            let integers = self
                .spec
                .rows
                .integrality()
                .contains(&column::Integrality::Integer);
            if !integers || self.spec.rows.emptied() {
                meter.charge(self.spec.weights.polish(1), tally::Tally::polished(1));
                return heur::Step::Failed(heur::Failure::Unmet);
            }
            let bought = self.bought();
            let mut read = 0_u64;
            loop {
                let spent = self.progress.read.saturating_add(read);
                let moving = self.state.phase == jump::Phase::Moving;
                let idle =
                    moving && spent.saturating_sub(self.progress.fallen) >= self.spec.limits.idle;
                if spent >= self.spec.limits.total
                    || idle
                    || (moving && self.state.standing.broken().is_empty())
                {
                    let extra = if moving && self.state.standing.broken().is_empty() {
                        let room = self.spec.limits.total.saturating_sub(spent).min(64_000);
                        self.polish_phase_two(room).1
                    } else {
                        0
                    };
                    self.charge(meter, read.saturating_add(extra).max(1));
                    return self.done();
                }
                if read >= bought {
                    self.charge(meter, read);
                    return heur::Step::Yield;
                }
                read = read.saturating_add(match self.state.phase {
                    jump::Phase::Rows(row) if row < self.spec.rows.len() => {
                        self.state.phase = jump::Phase::Rows(row.saturating_add(1));
                        let rows = Arc::clone(&self.spec.rows);
                        self.state.standing.read(&rows, &self.state.weighting, row)
                    }
                    jump::Phase::Rows(_) => {
                        self.state.phase = jump::Phase::Columns(0);
                        0
                    }
                    jump::Phase::Columns(column) if column < self.spec.rows.boxes().len() => {
                        self.state.phase = jump::Phase::Columns(column.saturating_add(1));
                        self.land(column)
                    }
                    jump::Phase::Columns(_) => {
                        self.state.phase = jump::Phase::Moving;
                        self.progress.reference = self.state.standing.penalty();
                        self.progress.lowest = self.progress.reference;
                        self.progress.fallen = spent;
                        self.progress.best = Some(jump::BestPoint {
                            broken: self.state.standing.broken().len(),
                            values: self.state.standing.values().to_vec(),
                        });
                        1
                    }
                    jump::Phase::Moving => self.step(spent),
                });
            }
        }
    }
}

use std::sync::Arc;

use milp_core::control::work;

use crate::heur::first::{self, rows, sweep};
use crate::heur::{self, draw};

/// Resumable weighted feasibility jump heuristic minimizing weighted row violations over integer
/// variable bounds without solving an LP.
#[derive(Clone, Debug)]
pub struct Jump {
    spec: JumpSpec,
    state: JumpState,
    progress: Progress,
}

/// Work and sampling limits bounding one [`Jump`] walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Limits {
    /// Number of positive-score columns sampled per move.
    pub sample: u32,
    /// Maximum entries read without a 10% reduction in best penalty before stopping.
    pub idle: u64,
    /// Maximum total entries read across the entire walk.
    pub total: u64,
    /// Row-weight threshold at which all row weights are halved.
    pub weight_cap: u64,
}

/// Outcome of Phase-II-only feasible objective polishing after reaching `broken == 0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PhaseTwoResult {
    /// No feasible cost-lowering column shift was applied.
    #[default]
    Unpolished,
    /// At least one feasible column shift strictly lowered the objective while preserving
    /// `broken == 0`.
    Improved,
}

/// Candidate column selection strategy during [`Jump`] moves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WalkFocus {
    /// Sample candidate columns uniformly across all positive-score columns.
    #[default]
    Uniform,
    /// Sample candidate columns from randomly drawn violated rows before falling back to
    /// uniform positive-score sampling.
    ViolatedRow,
}

/// Execution phase of a [`Jump`] walk between grain-bounded calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    /// Initializing row activities starting at the given row index.
    Rows(usize),
    /// Initializing column jump values and scores starting at the given column index.
    Columns(usize),
    /// Performing feasibility jump moves and local-minimum weight escapes.
    Moving,
}

/// Exact piecewise-linear violation function of a single row along a single column shift `d`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Piece {
    left: Option<Segment>,
    right: Option<Segment>,
}

/// One linear violation segment of a [`Piece`] along an integer column shift `d`.
///
/// Represents `start + slope * d`, active for `d < end` on the left side or `d > end` on the
/// right side of [`Piece`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Segment {
    end: i128,
    start: i128,
    slope: i128,
}

/// Constant-time deterministic dense index set supporting O(1) membership, insertion, removal,
/// and uniform indexed sampling.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Pool {
    members: Vec<usize>,
    places: Vec<Option<usize>>,
}

/// Cached jump values, scores, and positive-score candidate [`Pool`] across all columns.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Scores {
    landings: Vec<Option<landing::Landing>>,
    scores: Vec<i128>,
    good: Pool,
}

/// Current integer assignment, row activities, violated row [`Pool`], and weighted violation sum.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Standing {
    values: Vec<i64>,
    activities: Vec<Option<i128>>,
    broken: Pool,
    penalty: i128,
}

#[derive(Clone, Debug)]
pub(crate) struct JumpSpec {
    pub(crate) rows: Arc<rows::Rows>,
    pub(crate) id: heur::Id,
    pub(crate) limits: Limits,
    pub(crate) focus: WalkFocus,
    pub(crate) costs: Option<Arc<Vec<i64>>>,
    pub(crate) grain: work::Units,
    pub(crate) weights: work::Weights,
}

#[derive(Clone, Debug)]
pub(crate) struct JumpState {
    pub(crate) draw: draw::Draw,
    pub(crate) weighting: weighting::Weighting,
    pub(crate) standing: Standing,
    pub(crate) scores: Scores,
    pub(crate) phase: Phase,
}

#[derive(Clone, Debug)]
pub(crate) struct BestPoint {
    pub(crate) broken: usize,
    pub(crate) values: Vec<i64>,
}

#[derive(Clone, Debug)]
pub(crate) struct Progress {
    pub(crate) best: Option<BestPoint>,
    pub(crate) reference: i128,
    pub(crate) lowest: i128,
    pub(crate) fallen: u64,
    pub(crate) read: u64,
}

impl Jump {
    /// Creates a weighted feasibility jump walk over `rows` with identifier `id`, `(limits, draw)`
    /// controls, and `(grain, weights)` pacing.
    pub fn new(
        rows: Arc<rows::Rows>,
        id: heur::Id,
        (limits, draw): (Limits, draw::Draw),
        (grain, weights): (work::Units, work::Weights),
    ) -> Jump {
        let weighting = weighting::Weighting::new(rows.len(), limits.weight_cap);
        let standing = Standing::new(&rows);
        let scores = Scores::new(rows.boxes().len());

        Jump {
            spec: JumpSpec {
                rows,
                id,
                limits,
                focus: WalkFocus::default(),
                costs: None,
                grain,
                weights,
            },
            state: JumpState {
                draw,
                weighting,
                standing,
                scores,
                phase: Phase::Rows(0),
            },
            progress: Progress {
                best: None,
                reference: 0,
                lowest: 0,
                fallen: 0,
                read: 0,
            },
        }
    }

    /// Creates a weighted feasibility jump walk initialized at `initial` (clamped to column boxes).
    pub fn seeded(
        rows: Arc<rows::Rows>,
        id: heur::Id,
        (limits, draw): (Limits, draw::Draw),
        (grain, weights): (work::Units, work::Weights),
        initial: &[i64],
    ) -> Jump {
        let weighting = weighting::Weighting::new(rows.len(), limits.weight_cap);
        let standing = Standing::seeded(&rows, initial);
        let scores = Scores::new(rows.boxes().len());

        Jump {
            spec: JumpSpec {
                rows,
                id,
                limits,
                focus: WalkFocus::default(),
                costs: None,
                grain,
                weights,
            },
            state: JumpState {
                draw,
                weighting,
                standing,
                scores,
                phase: Phase::Rows(0),
            },
            progress: Progress {
                best: None,
                reference: 0,
                lowest: 0,
                fallen: 0,
                read: 0,
            },
        }
    }

    /// Attaches objective column costs for bounded Phase-II feasible polishing once `broken == 0`.
    pub fn with_costs(mut self, costs: Arc<Vec<i64>>) -> Jump {
        self.spec.costs = Some(costs);
        self
    }

    /// Sets the candidate sampling focus for this [`Jump`] walk.
    pub fn with_focus(mut self, focus: WalkFocus) -> Jump {
        self.spec.focus = focus;
        self
    }

    /// Returns the candidate sampling focus for this [`Jump`] walk.
    pub fn focus(&self) -> WalkFocus {
        self.spec.focus
    }

    /// Returns the row-weighting table.
    pub fn weighting(&self) -> &weighting::Weighting {
        &self.state.weighting
    }

    /// Returns the current point, row activities, violated row pool, and weighted penalty.
    pub fn standing(&self) -> &Standing {
        &self.state.standing
    }

    /// Returns the cached column jump landings, scores, and positive-score pool.
    pub fn scores(&self) -> &Scores {
        &self.state.scores
    }
}

impl Piece {
    /// Builds the exact piecewise-linear violation of a row at `activity` with `sides` along a
    /// column with `coefficient`, returning `None` for zero coefficient, empty sides, or overflow.
    pub fn of(activity: i128, sides: first::Sides, coefficient: i128) -> Option<Piece> {
        if coefficient == 0 {
            return None;
        }
        if let (Some(lower), Some(upper)) = (sides.lower(), sides.upper())
            && lower > upper
        {
            return None;
        }
        // Below the lower side the row lacks `lower - activity - a·d`; above the upper side it
        // has `activity + a·d - upper` too much.
        let below = |lower: i128| -> Option<(i128, i128)> {
            Some((lower.checked_sub(activity)?, coefficient.checked_neg()?))
        };
        let above = |upper: i128| -> Option<(i128, i128)> {
            Some((activity.checked_sub(upper)?, coefficient))
        };
        // With a positive coefficient the lower side breaks on the left, the upper on the right;
        // a negative one the reverse.
        let (on_left, on_right) = match coefficient > 0 {
            true => (sides.lower().map(below), sides.upper().map(above)),
            false => (sides.upper().map(above), sides.lower().map(below)),
        };
        let left = match on_left {
            Some(Some((start, slope))) => {
                // The first d at which the piece is nought or below: start + slope·d <= 0.
                let end = sweep::Choice::ceil(start, slope.checked_neg()?);
                Some(Segment { end, start, slope })
            }
            Some(None) => return None,
            None => None,
        };
        let right = match on_right {
            Some(Some((start, slope))) => {
                // The last d at which the piece is nought or below.
                let end = sweep::Choice::floor(start.checked_neg()?, slope);
                Some(Segment { end, start, slope })
            }
            Some(None) => return None,
            None => None,
        };

        Some(Piece { left, right })
    }

    /// Returns the left violation [`Segment`] (`shift < segment.end()`), if present.
    pub fn left(self) -> Option<Segment> {
        self.left
    }

    /// Returns the right violation [`Segment`] (`shift > segment.end()`), if present.
    pub fn right(self) -> Option<Segment> {
        self.right
    }

    /// Evaluates the saturating violation of this piece at integer `shift`.
    pub fn violation(self, shift: i128) -> i128 {
        let value = |segment: Segment| {
            segment
                .start
                .saturating_add(segment.slope.saturating_mul(shift))
        };
        match (self.left, self.right) {
            (Some(left), _) if shift < left.end => value(left),
            (_, Some(right)) if shift > right.end => value(right),
            _ => 0,
        }
    }
}

impl Segment {
    /// Returns the integer shift boundary where this violation segment becomes active
    /// (`shift < end` on the left side, `shift > end` on the right side).
    pub fn end(self) -> i128 {
        self.end
    }

    /// Returns the constant term of the linear violation `start + slope * shift`.
    pub fn start(self) -> i128 {
        self.start
    }

    /// Returns the linear slope with respect to the integer column shift.
    pub fn slope(self) -> i128 {
        self.slope
    }
}

impl Pool {
    /// Creates an empty pool supporting slots in `0..count`.
    pub fn new(count: usize) -> Pool {
        Pool {
            members: Vec::new(),
            places: vec![None; count],
        }
    }

    /// Returns the number of slots currently in the pool.
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// Returns `true` when the pool contains no slots.
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Returns the dense slice of member slots.
    pub fn members(&self) -> &[usize] {
        &self.members
    }

    /// Returns the slot at dense position `place`, if in range.
    pub fn get(&self, place: usize) -> Option<usize> {
        self.members.get(place).copied()
    }

    /// Returns `true` when `slot` is present in the pool.
    pub fn contains(&self, slot: usize) -> bool {
        self.places.get(slot).copied().flatten().is_some()
    }

    /// Inserts or removes `slot` so its membership equals `member`.
    pub fn set(&mut self, slot: usize, member: bool) {
        match (member, self.contains(slot)) {
            (true, false) => self.insert(slot),
            (false, true) => self.remove(slot),
            (true, true) | (false, false) => {}
        }
    }

    fn insert(&mut self, slot: usize) {
        let Some(place) = self.places.get_mut(slot) else {
            return;
        };
        *place = Some(self.members.len());
        self.members.push(slot);
    }

    fn remove(&mut self, slot: usize) {
        let Some(place) = self.places.get_mut(slot).and_then(Option::take) else {
            return;
        };
        if place >= self.members.len() {
            return;
        }
        self.members.swap_remove(place);
        if let Some(moved) = self.members.get(place).copied()
            && let Some(entry) = self.places.get_mut(moved)
        {
            *entry = Some(place);
        }
    }
}

impl Scores {
    /// Creates an empty score table for `columns` columns.
    pub fn new(columns: usize) -> Scores {
        Scores {
            landings: vec![None; columns],
            scores: vec![0; columns],
            good: Pool::new(columns),
        }
    }

    /// Returns the cached jump landing of `column`, if any.
    pub fn landing(&self, column: usize) -> Option<landing::Landing> {
        self.landings.get(column).copied().flatten()
    }

    /// Returns the cached violation-reduction score of `column`.
    pub fn score(&self, column: usize) -> i128 {
        self.scores.get(column).copied().unwrap_or(0)
    }

    /// Returns the pool of columns having a valid landing and positive score.
    pub fn good(&self) -> &Pool {
        &self.good
    }

    /// Sets `column`'s cached `landing` and `score`, updating the positive-score pool.
    pub fn set(&mut self, column: usize, landing: Option<landing::Landing>, score: i128) {
        if let (Some(slot), Some(held)) =
            (self.landings.get_mut(column), self.scores.get_mut(column))
        {
            *slot = landing;
            *held = score;
        }
        self.good.set(column, landing.is_some() && score > 0);
    }

    /// Adds saturating `change` to `column`'s cached score and refreshes its pool membership.
    pub fn add(&mut self, column: usize, change: i128) {
        let Some(held) = self.scores.get_mut(column) else {
            return;
        };
        *held = held.saturating_add(change);
        let good = *held > 0 && self.landing(column).is_some();
        self.good.set(column, good);
    }
}

impl Standing {
    /// Initializes every column to its box value nearest zero with all row activities unread.
    pub fn new(rows: &rows::Rows) -> Standing {
        Standing {
            values: rows
                .boxes()
                .iter()
                // Zero moved into the box; the lower bound where the box is empty.
                .map(|(lower, upper)| 0_i64.min(*upper).max(*lower))
                .collect(),
            activities: vec![None; rows.len()],
            broken: Pool::new(rows.len()),
            penalty: 0,
        }
    }

    /// Initializes each column to `initial[slot]` clamped to its active box (falling back to the
    /// box value nearest zero when absent) with all row activities unread.
    pub fn seeded(rows: &rows::Rows, initial: &[i64]) -> Standing {
        Standing {
            values: rows
                .boxes()
                .iter()
                .enumerate()
                .map(|(slot, (lower, upper))| {
                    let seed = initial.get(slot).copied().unwrap_or(0);
                    seed.min(*upper).max(*lower)
                })
                .collect(),
            activities: vec![None; rows.len()],
            broken: Pool::new(rows.len()),
            penalty: 0,
        }
    }

    /// Returns the current integer assignment vector.
    pub fn values(&self) -> &[i64] {
        &self.values
    }

    /// Returns all cached row activities (`None` where unread or overflowed).
    pub fn activities(&self) -> &[Option<i128>] {
        &self.activities
    }

    /// Returns the cached exact activity of `row`, if finite.
    pub fn activity(&self, row: usize) -> Option<i128> {
        self.activities.get(row).copied().flatten()
    }

    /// Returns the pool of currently violated (or overflowed) rows.
    pub fn broken(&self) -> &Pool {
        &self.broken
    }

    /// Returns the current saturating weighted violation sum across priced rows.
    pub fn penalty(&self) -> i128 {
        self.penalty
    }

    /// Evaluates `row`'s activity from current values, updates status and penalty, and returns
    /// entries read.
    pub fn read(&mut self, rows: &rows::Rows, weighting: &weighting::Weighting, row: usize) -> u64 {
        let activity = rows.activity(row, &self.values);
        self.set(rows, weighting, row, activity);

        u64::try_from(rows.terms(row).len())
            .unwrap_or(u64::MAX)
            .saturating_add(1)
    }

    /// Sets `column`'s value to `value`.
    pub fn place(&mut self, column: usize, value: i64) {
        if let Some(slot) = self.values.get_mut(column) {
            *slot = value;
        }
    }

    /// Updates `row`'s cached `activity`, broken-pool membership, and weighted penalty contribution.
    pub fn set(
        &mut self,
        rows: &rows::Rows,
        weighting: &weighting::Weighting,
        row: usize,
        activity: Option<i128>,
    ) {
        let Some(slot) = self.activities.get_mut(row) else {
            return;
        };
        let before = weighting.term(rows, row, *slot);
        *slot = activity;
        self.penalty = self
            .penalty
            .saturating_sub(before)
            .saturating_add(weighting.term(rows, row, activity));
        self.broken
            .set(row, rows.status(row, activity) != first::Status::Met);
    }

    /// Adds one unscaled violation of `row` to the weighted penalty after bumping `row`'s weight.
    pub fn bumped(&mut self, rows: &rows::Rows, row: usize) {
        let violation = weighting::Weighting::violation(rows, row, self.activity(row)).unwrap_or(0);
        self.penalty = self.penalty.saturating_add(violation);
    }

    /// Recomputes the total weighted penalty after row weights are halved, returning entries read.
    pub fn reprice(&mut self, rows: &rows::Rows, weighting: &weighting::Weighting) -> u64 {
        self.penalty = self
            .activities
            .iter()
            .enumerate()
            .fold(0_i128, |sum, (row, activity)| {
                sum.saturating_add(weighting.term(rows, row, *activity))
            });

        u64::try_from(self.activities.len()).unwrap_or(u64::MAX)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::control::work;
    use milp_core::lp::domain;
    use milp_core::lp::structure::slots;
    use milp_core::model::column as core_column;
    use milp_core::model::row as core_row;
    use milp_core::model::{builder, problem};
    use milp_core::space::method;
    use milp_simplex::{column, row};

    use crate::heur::Heuristic as _;
    use crate::heur::first::{self, rows};
    use crate::heur::jump::{self, landing, weighting};
    use crate::heur::{self, candidate, draw};

    struct NoSub;

    impl method::SubSolve for NoSub {
        fn solve(
            &self,
            _: &problem::MipProblem,
            _: work::Units,
            _: &mut work::Meter,
        ) -> method::SubSolveOutcome {
            method::SubSolveOutcome::Unsolved
        }
    }

    // A small generator of its own, so the drawn programs are the same on every run.
    struct Drawn(u64);

    impl Drawn {
        fn next(&mut self, below: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % below
        }

        fn between(&mut self, low: i64, high: i64) -> i64 {
            low + i64::try_from(self.next(u64::try_from(high - low + 1).unwrap())).unwrap()
        }
    }

    // Columns of small boxes, integer and continuous, and rows of every kind of side.
    fn program(drawn: &mut Drawn) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        let columns: Vec<_> = (0..drawn.between(2, 7))
            .map(|_| {
                let lower = drawn.between(-3, 1);
                let upper = lower + drawn.between(0, 5);
                let kind = match drawn.next(4) {
                    0 => core_column::Integrality::Continuous,
                    _ => core_column::Integrality::Integer,
                };
                built
                    .column(column::Bounds::new(lower, upper).unwrap(), kind)
                    .unwrap()
            })
            .collect();
        for slot in 0..drawn.between(1, 7) {
            let mut terms = Vec::new();
            for column in &columns {
                if drawn.next(3) > 0 {
                    let value = drawn.between(-5, 5);
                    terms.push((*column, if value == 0 { 1 } else { value }));
                }
            }
            if terms.is_empty() {
                continue;
            }
            let side = drawn.between(-7, 7);
            let range = match drawn.next(4) {
                0 => row::Range::AtMost(side),
                1 => row::Range::AtLeast(side),
                2 => row::Range::Equal(side),
                _ => row::Range::between(side, side + drawn.between(0, 5)).unwrap(),
            };
            let _ = built.row(
                terms,
                range,
                core_row::Origin::Model(core_row::Tag::new(u32::try_from(slot).unwrap())),
            );
        }

        built.build()
    }

    fn limits(sample: u32, total: u64) -> jump::Limits {
        jump::Limits {
            sample,
            idle: total,
            total,
            weight_cap: 1 << 20,
        }
    }

    fn jumping(rows: &Arc<rows::Rows>, limits: jump::Limits, seed: u64) -> jump::Jump {
        jump::Jump::new(
            Arc::clone(rows),
            heur::Id::new(12),
            (limits, draw::Draw::seeded(&[seed])),
            (work::Units::new(1), work::Weights::default()),
        )
    }

    fn advance(
        jump: &mut jump::Jump,
        problem: &problem::MipProblem,
    ) -> (heur::Step<Vec<candidate::Candidate>>, work::Meter) {
        let domain = domain::Domain::new(vec![]);
        let slots = slots::Slots::new(None, None, None, None, None);
        let view = heur::View::new(problem, &domain, None, None, None, &slots, &NoSub);
        let mut meter = work::Meter::default();
        let step = jump.advance(&view, &mut meter);

        (step, meter)
    }

    // The summed weighted violation of a column's rows at a shift, from scratch.
    fn penalty(
        rows: &rows::Rows,
        weighting: &weighting::Weighting,
        activities: &[Option<i128>],
        column: usize,
        shift: i128,
    ) -> i128 {
        rows.column(column)
            .iter()
            .filter_map(|(row, coefficient)| {
                let now = activities.get(*row).copied().flatten();
                weighting::Weighting::violation(rows, *row, now)?;
                let moved = now? + i128::from(*coefficient) * shift;
                let violation = weighting::Weighting::violation(rows, *row, Some(moved)).unwrap();
                Some(i128::from(weighting.weight(*row)) * violation)
            })
            .sum()
    }

    fn recount(rows: &rows::Rows, values: &[i64]) -> usize {
        (0..rows.len())
            .filter(|row| rows.status(*row, rows.activity(*row, values)) != first::Status::Met)
            .count()
    }

    // After every call of every run: the kept activities and the count of broken rows equal a
    // recount from scratch, every weight is positive and below the cap, every column's kept score is
    // its saving at its jump value read afresh, and every jump value is a least of its rows' weighted
    // violation over its box less its value, by a scan of the box.
    #[test]
    fn every_call_keeps_the_count_the_scores_and_the_least_landing() {
        let mut drawn = Drawn(147);
        for _ in 0..400 {
            let problem = program(&mut drawn);
            let rows = Arc::new(rows::Rows::new(
                &problem,
                &milp_core::space::hold::Caps::default(),
                &[],
            ));
            let mut jump = jumping(&rows, limits(3, 2_000), drawn.next(1_000));
            for _ in 0..200 {
                let (step, _) = advance(&mut jump, &problem);
                let standing = jump.standing();
                let values = standing.values().to_vec();
                if matches!(jump.state.phase, jump::Phase::Moving) {
                    let activities: Vec<Option<i128>> = (0..rows.len())
                        .map(|row| rows.activity(row, &values))
                        .collect();
                    assert_eq!(standing.activities(), activities.as_slice());
                    assert_eq!(standing.broken().len(), recount(&rows, &values));
                    let weighting = jump.weighting();
                    assert!(
                        weighting
                            .weights()
                            .iter()
                            .all(|weight| *weight >= 1 && *weight < 1 << 20)
                    );
                    for column in 0..rows.boxes().len() {
                        let Some(kept) = jump.scores().landing(column) else {
                            continue;
                        };
                        let score = kept.score(&rows, column, &activities, weighting);
                        assert_eq!(jump.scores().score(column), score, "column {column}");
                        let (lower, upper) = *rows.boxes().get(column).unwrap();
                        let value = *values.get(column).unwrap();
                        let fresh = landing::Landing::of(
                            &rows,
                            column,
                            value,
                            (lower, upper),
                            &activities,
                            weighting,
                        );
                        let least = (i128::from(lower - value)..=i128::from(upper - value))
                            .filter(|shift| *shift != 0)
                            .map(|shift| penalty(&rows, weighting, &activities, column, shift))
                            .min();
                        let found = fresh.map(|fresh| {
                            penalty(&rows, weighting, &activities, column, fresh.shift())
                        });
                        assert_eq!(
                            found, least,
                            "column {column} at {value} in [{lower}, {upper}]"
                        );
                    }
                }
                match step {
                    heur::Step::Yield => {}
                    heur::Step::Done(candidates) => {
                        for candidate in candidates {
                            match candidate {
                                candidate::Candidate::Complete(point) => {
                                    assert_eq!(recount(&rows, point.values()), 0);
                                }
                                candidate::Candidate::Integral(point) => {
                                    assert!(
                                        point
                                            .values()
                                            .iter()
                                            .zip(rows.boxes())
                                            .all(|(value, (lower, upper))| lower <= value
                                                && value <= upper)
                                    );
                                }
                                candidate::Candidate::Partial(_) => panic!("a partial point"),
                            }
                        }
                        break;
                    }
                    heur::Step::Failed(_) => break,
                }
            }
        }
    }

    // Two runs from the same seed take the same calls to the same point, charged alike.
    #[test]
    fn a_seeded_run_repeats() {
        let mut drawn = Drawn(12);
        for _ in 0..200 {
            let problem = program(&mut drawn);
            let rows = Arc::new(rows::Rows::new(
                &problem,
                &milp_core::space::hold::Caps::default(),
                &[],
            ));
            let seed = drawn.next(1_000);
            let run = || {
                let mut jump = jumping(&rows, limits(2, 5_000), seed);
                let mut calls = Vec::new();
                loop {
                    let (step, meter) = advance(&mut jump, &problem);
                    let ended = !matches!(step, heur::Step::Yield);
                    calls.push((step, meter));
                    if ended {
                        return calls;
                    }
                }
            };
            assert_eq!(run(), run());
        }
    }

    // Coefficients and boxes near 2^62 never wrap the penalty: every weight stays positive and below
    // the cap, a run ends, and its point lies in the boxes.
    #[test]
    fn coefficients_near_the_exact_range_never_wrap_the_penalty() {
        let mut built = builder::Builder::new();
        let limit = column::Bounds::LIMIT;
        let wide = column::Bounds::new(-limit, limit).unwrap();
        let columns: Vec<_> = (0..40)
            .map(|_| {
                built
                    .column(wide, core_column::Integrality::Integer)
                    .unwrap()
            })
            .collect();
        let problem = built.build();
        let huge = 1_i64 << 62;
        let held: Vec<first::Limit> = (0..6_i64)
            .map(|row| {
                first::Limit::new(
                    columns
                        .iter()
                        .enumerate()
                        .map(|(at, column)| {
                            let sign = if (at as i64 + row) % 3 == 0 { -1 } else { 1 };
                            (*column, sign * (huge - at as i64))
                        })
                        .collect(),
                    i128::from(-huge),
                )
            })
            .collect();
        let rows = Arc::new(rows::Rows::new(
            &problem,
            &milp_core::space::hold::Caps::default(),
            &held,
        ));
        let mut jump = jump::Jump::new(
            Arc::clone(&rows),
            heur::Id::new(12),
            (
                jump::Limits {
                    sample: 25,
                    idle: 1 << 16,
                    total: 1 << 16,
                    weight_cap: 4,
                },
                draw::Draw::seeded(&[1]),
            ),
            (work::Units::new(64), work::Weights::default()),
        );
        for _ in 0..10_000 {
            let (step, _) = advance(&mut jump, &problem);
            assert!(
                jump.weighting()
                    .weights()
                    .iter()
                    .all(|weight| *weight >= 1 && *weight < 4)
            );
            match step {
                heur::Step::Yield => continue,
                heur::Step::Done(candidates) => {
                    for candidate in candidates {
                        let (candidate::Candidate::Complete(point)
                        | candidate::Candidate::Integral(point)
                        | candidate::Candidate::Partial(point)) = candidate;
                        assert!(
                            point
                                .values()
                                .iter()
                                .all(|value| (-limit..=limit).contains(value))
                        );
                    }
                    return;
                }
                heur::Step::Failed(_) => return,
            }
        }
        panic!("the run never ended");
    }

    // A weight that reaches the cap halves every weight, rounded up and never below one.
    #[test]
    fn a_weight_at_the_cap_halves_every_weight() {
        let mut weighting = weighting::Weighting::new(3, 4);
        assert!(!weighting.bump(0));
        assert!(!weighting.bump(0));
        assert!(!weighting.bump(1));
        assert_eq!(weighting.weights(), &[3, 2, 1]);
        assert!(weighting.bump(0));
        assert_eq!(weighting.weights(), &[2, 1, 1]);
    }

    #[test]
    fn a_piece_exposes_left_and_right_violation_segments() {
        let piece = jump::Piece::of(5, first::Sides::new(Some(2), Some(8)), 2).unwrap();
        let left = piece.left().unwrap();
        let right = piece.right().unwrap();
        assert_eq!((left.end(), left.start(), left.slope()), (-1, -3, -2));
        assert_eq!((right.end(), right.start(), right.slope()), (1, -3, 2));
        assert_eq!(piece.violation(-2), 1);
        assert_eq!(piece.violation(0), 0);
        assert_eq!(piece.violation(2), 1);
    }

    mod stops {
        use std::sync::Arc;

        use milp_core::control::work;
        use milp_core::model::column as core_column;
        use milp_core::model::row as core_row;
        use milp_core::model::{builder, problem};
        use milp_simplex::{column, row};

        use crate::heur::first::rows;
        use crate::heur::{self, candidate, draw, jump};

        // Integer columns in [0, 10], one row each of `sides` over all of them, in order.
        fn program(columns: usize, sides: &[row::Range]) -> problem::MipProblem {
            let mut built = builder::Builder::new();
            let ids: Vec<_> = (0..columns)
                .map(|_| {
                    built
                        .column(
                            column::Bounds::new(0, 10).unwrap(),
                            core_column::Integrality::Integer,
                        )
                        .unwrap()
                })
                .collect();
            for (slot, side) in sides.iter().enumerate() {
                let _ = built.row(
                    ids.iter().map(|id| (*id, 1)).collect(),
                    *side,
                    core_row::Origin::Model(core_row::Tag::new(u32::try_from(slot).unwrap())),
                );
            }

            built.build()
        }

        fn jumping(rows: &Arc<rows::Rows>, (idle, total): (u64, u64), grain: u64) -> jump::Jump {
            jump::Jump::new(
                Arc::clone(rows),
                heur::Id::new(12),
                (
                    jump::Limits {
                        sample: 25,
                        idle,
                        total,
                        weight_cap: 1 << 20,
                    },
                    draw::Draw::seeded(&[147]),
                ),
                (work::Units::new(grain), work::Weights::default()),
            )
        }

        // A walk whose reading limit ends it before it read every row claims no point: the rows read
        // first are met at the start, the one after them is not.
        #[test]
        fn a_walk_cut_off_among_its_rows_claims_nothing() {
            let problem = program(2, &[row::Range::AtMost(5), row::Range::AtLeast(1)]);
            let rows = Arc::new(rows::Rows::new(
                &problem,
                &milp_core::space::hold::Caps::default(),
                &[],
            ));
            let mut jump = jumping(&rows, (1 << 20, 1), 1 << 20);
            let mut ended = None;
            for _ in 0..16 {
                match super::advance(&mut jump, &problem).0 {
                    heur::Step::Yield => continue,
                    done => {
                        ended = Some(done);
                        break;
                    }
                }
            }
            assert_eq!(ended, Some(heur::Step::Failed(heur::Failure::Unmet)));
        }

        // A fall by a tenth late in one call is dated at the entries read up to it, the call's own
        // included, so the idle window starts there: the move that meets the row is the last fall, read
        // at every entry the walk charged.
        #[test]
        fn a_fall_late_in_a_call_dates_the_idle_window_from_every_entry_read() {
            let problem = program(1, &[row::Range::AtLeast(10)]);
            let rows = Arc::new(rows::Rows::new(
                &problem,
                &milp_core::space::hold::Caps::default(),
                &[],
            ));
            let mut jump = jumping(&rows, (1 << 20, 1 << 20), 1 << 20);
            let (step, _) = super::advance(&mut jump, &problem);
            let heur::Step::Done(candidates) = step else {
                panic!("one call meets the row: {step:?}");
            };
            assert!(matches!(
                candidates.as_slice(),
                [candidate::Candidate::Complete(_)]
            ));
            assert!(jump.progress.read > 1);
            assert_eq!(jump.progress.fallen, jump.progress.read);
        }

        // Seeded jumps with custom bounds and pure-integer-row filtering respect tightened boxes,
        // ignore mixed rows in the pure-integer view, and reach feasibility via `run_to_end`.
        #[test]
        fn seeded_jump_with_bounds_and_pure_integer_rows_finds_feasible_point() {
            let mut built = builder::Builder::new();
            let (Ok(b01), Ok(b0_10)) = (column::Bounds::new(0, 1), column::Bounds::new(0, 10))
            else {
                return;
            };
            let Ok(x0) = built.column(b01, core_column::Integrality::Integer) else {
                return;
            };
            let Ok(x1) = built.column(b01, core_column::Integrality::Integer) else {
                return;
            };
            let Ok(y0) = built.column(b0_10, core_column::Integrality::Continuous) else {
                return;
            };
            let _ = built.row(
                vec![(x0, 1), (x1, 1)],
                row::Range::AtLeast(1),
                core_row::Origin::Model(core_row::Tag::new(0)),
            );
            let _ = built.row(
                vec![(x0, 1), (y0, -1)],
                row::Range::Equal(0),
                core_row::Origin::Model(core_row::Tag::new(1)),
            );
            let problem = built.build();

            let tightened = vec![(0, 0), (0, 1), (0, 10)];
            let pure = rows::Rows::with_bounds_pure_integer(&problem, &tightened);
            assert!(pure.is_some());
            if let Some(pure_rows) = pure {
                assert_eq!(pure_rows.len(), 1);
                let mut walker = jump::Jump::seeded(
                    Arc::new(pure_rows),
                    heur::Id::new(14),
                    (
                        jump::Limits {
                            sample: 25,
                            idle: 10_000,
                            total: 50_000,
                            weight_cap: 1 << 20,
                        },
                        draw::Draw::seeded(&[42]),
                    ),
                    (work::Units::new(1024), work::Weights::default()),
                    &[0, 0, 0],
                );
                let (found, broken, read) = walker.run_to_end();
                assert_eq!(broken, 0);
                assert!(read > 0);
                assert!(found.is_some());
                if let Some(point) = found {
                    assert_eq!(point.value(x0), Some(0));
                    assert_eq!(point.value(x1), Some(1));
                }
            }

            let with_limit = rows::Rows::with_bounds(
                &problem,
                &[(0, 1), (0, 1), (0, 10)],
                &[crate::heur::first::Limit::new(vec![(x0, 1), (x1, 1)], 1)],
            );
            assert_eq!(with_limit.len(), 3);
        }

        #[test]
        fn landing_of_biased_prefers_lower_cost_on_violation_ties() {
            let mut built = builder::Builder::new();
            let bounds = column::Bounds::new(0, 2).unwrap();
            let x0 = built
                .column(bounds, core_column::Integrality::Integer)
                .unwrap();
            let x1 = built
                .column(bounds, core_column::Integrality::Integer)
                .unwrap();
            let _ = built.row(
                vec![(x0, 1), (x1, 1)],
                row::Range::AtLeast(1),
                core_row::Origin::Model(core_row::Tag::new(0)),
            );
            let problem = built.build();
            let table = rows::Rows::with_bounds(&problem, &[(0, 2), (0, 2)], &[]);
            let weighting = jump::weighting::Weighting::new(table.len(), 1 << 20);
            let activities = vec![Some(4_i128)];
            // At (2, 2), shifting x0 by -1 or -2 keeps x0 + x1 >= 1 (0 violation);
            // positive objective cost prefers -2 over -1 when biased.
            let biased = jump::landing::Landing::of_biased(
                &table,
                0,
                2,
                (0, 2),
                &activities,
                &weighting,
                Some((5, 0.0)),
            )
            .unwrap();
            assert_eq!(biased.shift(), -2);
        }

        #[test]
        fn phase_two_polish_lowers_cost_while_preserving_feasibility() {
            let mut built = builder::Builder::new();
            let bounds = column::Bounds::new(0, 1).unwrap();
            let x0 = built
                .column(bounds, core_column::Integrality::Integer)
                .unwrap();
            let x1 = built
                .column(bounds, core_column::Integrality::Integer)
                .unwrap();
            // x0 + x1 >= 1: starting from (1, 1) (broken == 0), Phase-II polish can drop x0 to 0
            // (cost 5) while keeping x1 = 1 so feasibility stays intact and cost drops from 7 to 2.
            let _ = built.row(
                vec![(x0, 1), (x1, 1)],
                row::Range::AtLeast(1),
                core_row::Origin::Model(core_row::Tag::new(0)),
            );
            let problem = built.build();
            let table = Arc::new(rows::Rows::with_bounds(&problem, &[(0, 1), (0, 1)], &[]));
            let mut walker = jump::Jump::seeded(
                table,
                heur::Id::new(14),
                (
                    jump::Limits {
                        sample: 25,
                        idle: 10_000,
                        total: 50_000,
                        weight_cap: 1 << 20,
                    },
                    draw::Draw::seeded(&[7]),
                ),
                (work::Units::new(1024), work::Weights::default()),
                &[1, 1],
            )
            .with_costs(Arc::new(vec![5, 2]));

            let (found, broken, _read) = walker.run_to_end();
            assert_eq!(broken, 0);
            let pt = found.unwrap();
            assert_eq!(pt.value(x0), Some(0));
            assert_eq!(pt.value(x1), Some(1));
        }

        #[test]
        fn violated_row_focus_solves_feasible_instance() {
            let mut built = builder::Builder::new();
            let bounds = column::Bounds::new(0, 1).unwrap();
            let x0 = built
                .column(bounds, core_column::Integrality::Integer)
                .unwrap();
            let x1 = built
                .column(bounds, core_column::Integrality::Integer)
                .unwrap();
            let _ = built.row(
                vec![(x0, 1), (x1, 1)],
                row::Range::AtLeast(1),
                core_row::Origin::Model(core_row::Tag::new(0)),
            );
            let problem = built.build();
            let table = Arc::new(rows::Rows::with_bounds(&problem, &[(0, 1), (0, 1)], &[]));
            let mut walker = jump::Jump::seeded(
                table,
                heur::Id::new(14),
                (
                    jump::Limits {
                        sample: 1,
                        idle: 10_000,
                        total: 50_000,
                        weight_cap: 1 << 20,
                    },
                    draw::Draw::seeded(&[11]),
                ),
                (work::Units::new(1024), work::Weights::default()),
                &[0, 0],
            )
            .with_focus(jump::WalkFocus::ViolatedRow);
            assert_eq!(walker.focus(), jump::WalkFocus::ViolatedRow);

            let (found, broken, _read) = walker.run_to_end();
            assert_eq!(broken, 0);
            let pt = found.unwrap();
            assert!(pt.value(x0).unwrap() + pt.value(x1).unwrap() >= 1);
        }
    }
}
