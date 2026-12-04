//! Exact continuous-column completion and integer settling over a shared problem layout.

pub(crate) mod filling {
    //! Activity-based bound propagation.
    //!
    //! # References
    //!
    //! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use milp_core::space::point;

    use crate::heur::completion;
    use crate::heur::improvement;

    // A point's integer values with a box for each continuous column, over the rows that hold a
    // continuous column and no others: the integer columns are fixed, so every other row is the
    // same whatever the continuous columns take, and reading it would cost its length for nothing.
    // Each such row is read once for what its integer columns sum to; its least and most activity
    // are then kept as the boxes move, and a row is read again only on a side its activity moved
    // towards and can pass, so a long row of many columns, each closed by a short row of its own,
    // is not read once per column. A box is narrowed to whole numbers, rounded inwards, since the
    // point it ends as is integral: a bound of two and a half leaves three, where rounding outwards
    // would leave an end no row accepts. Every narrowing can be undone back to a mark. Every entry
    // read is counted. The boxes and the rows' sums are kept by their places in the layout's part
    // (`completion::Part`), so what a filling builds is the size of that part, not of the problem. What
    // it builds before reading a row (the values, each continuous column's box with the literals
    // that close it, and the rows' flags) is counted apart from what it reads, which caps it.
    #[derive(Clone, Debug)]
    pub(crate) struct Filling<'a> {
        layout: &'a improvement::Layout,
        part: &'a completion::Part,
        values: Vec<i128>,
        // A box for each continuous column, by its place in the part.
        boxes: Vec<(i128, i128)>,
        lines: lines::Lines,
        trail: Vec<(usize, (i128, i128))>,
        due: due::Due,
        touched: u64,
        prepared: u64,
    }

    impl<'a> Filling<'a> {
        // The given point's integer values, each continuous column's box under the layout's limits
        // and the indicator records its integer literals put in force, and every row a side of
        // which the boxes can pass due a reading; when it ends first, with the entries it built.
        pub(crate) fn new(
            layout: &'a improvement::Layout,
            part: &'a completion::Part,
            given: &point::Point,
        ) -> Result<Filling<'a>, (completion::Ended, u64)> {
            if given.values().len() != layout.width() || !part.fits(layout) {
                return Err((completion::Ended::Foreign, 0));
            }
            let values: Vec<i128> = given.values().iter().copied().map(i128::from).collect();
            let whole = |slot: usize| part.place(slot).is_none();
            let mut boxes: Vec<(i128, i128)> = Vec::with_capacity(part.continuous().len());
            let mut prepared = values.len() as u64;
            for column in part.continuous() {
                let (lower, upper) = layout.range(*column);
                let forced = layout.forced_by(*column);
                prepared = prepared
                    .saturating_add(1)
                    .saturating_add(forced.len() as u64);
                let closed = forced.iter().any(|literal| {
                    whole(*literal) && values.get(*literal).is_some_and(|value| *value >= 1)
                });
                let held = match closed {
                    true => (lower.max(0), upper.min(0)),
                    false => (lower, upper),
                };
                if held.0 > held.1 {
                    return Err((completion::Ended::Empty, prepared));
                }
                boxes.push(held);
            }
            let prepared = prepared.saturating_add(part.height() as u64);
            let (lines, touched) = lines::Lines::read(layout, part, &values, &boxes);
            let due = due::Due::new(part.height(), lines.due(layout, part));

            Ok(Filling {
                layout,
                part,
                values,
                boxes,
                lines,
                trail: Vec::new(),
                due,
                touched,
                prepared,
            })
        }

        pub(crate) fn touched(&self) -> u64 {
            self.touched
        }

        pub(crate) fn prepared(&self) -> u64 {
            self.prepared
        }

        pub(crate) fn charge(&mut self, entries: usize) {
            self.touched = self
                .touched
                .saturating_add(u64::try_from(entries).unwrap_or(u64::MAX));
        }

        // The continuous columns, in column order.
        pub(crate) fn continuous(&self) -> &[usize] {
            self.part.continuous()
        }

        pub(crate) fn range(&self, column: usize) -> Option<(i128, i128)> {
            self.part
                .place(column)
                .and_then(|place| self.boxes.get(place).copied())
        }

        pub(crate) fn mark(&self) -> usize {
            self.trail.len()
        }

        // Every box as it stood at the mark, and nothing due a reading: a mark is taken where the
        // rows were all read.
        pub(crate) fn undo(&mut self, mark: usize) {
            while self.trail.len() > mark {
                let Some((place, before)) = self.trail.pop() else {
                    break;
                };
                self.place(place, before);
            }
            self.due.clear();
        }

        // The column at the value, then every row due read until nothing changes.
        pub(crate) fn fix(
            &mut self,
            column: usize,
            value: i128,
            limit: u64,
        ) -> Result<(), completion::Ended> {
            if let Some(place) = self.part.place(column) {
                self.narrow(place, (value, value))?;
            }

            self.propagate(limit)
        }

        // Reads the rows due a reading, least first, until none is due, one cannot be met, or the
        // entries read reach the limit.
        pub(crate) fn propagate(&mut self, limit: u64) -> Result<(), completion::Ended> {
            while let Some(line) = self.due.pop_first() {
                if self.touched >= limit {
                    self.due.insert(line);
                    return Err(completion::Ended::Spent);
                }
                self.read(line)?;
            }

            Ok(())
        }

        // The point: the integer values as given and each continuous column at its box's one value;
        // none while a box is still wide or a value leaves 64 bits.
        pub(crate) fn point(&self) -> Option<point::Point> {
            self.values
                .iter()
                .enumerate()
                .map(|(slot, value)| match self.range(slot) {
                    Some((lower, upper)) if lower == upper => i64::try_from(lower).ok(),
                    Some(_) => None,
                    None => i64::try_from(*value).ok(),
                })
                .collect::<Option<Vec<i64>>>()
                .map(point::Point::new)
        }

        // One row against the boxes: empty when its activity cannot reach its range, else each
        // continuous column's box narrowed to the whole numbers the rest of the row leaves it, each
        // term read against the sums as the terms before it left them.
        fn read(&mut self, line: usize) -> Result<(), completion::Ended> {
            let part = self.part;
            let Some(row) = part.row(line) else {
                return Ok(());
            };
            let (lower, upper) = self.layout.side(row);
            let terms = part.terms(line);
            self.touched = self
                .touched
                .saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
            for (place, a) in terms {
                let Some((least, most)) = self.lines.sum(line) else {
                    return Ok(());
                };
                if least > upper || most < lower {
                    return Err(completion::Ended::Empty);
                }
                let Some((low, high)) = self
                    .boxes
                    .get(*place)
                    .and_then(|held| lines::Lines::ends(*a, *held))
                else {
                    continue;
                };
                let a = i128::from(*a);
                // What the row leaves the term on each side, once the others sit at their ends.
                let above = (upper < improvement::Layout::OPEN)
                    .then(|| upper.checked_sub(least.checked_sub(low)?))
                    .flatten();
                let below = (lower > -improvement::Layout::OPEN)
                    .then(|| lower.checked_sub(most.checked_sub(high)?))
                    .flatten();
                let floor = |value: i128, by: i128| value.div_euclid(by);
                let ceiling = |value: i128, by: i128| -(-value).div_euclid(by);
                let (at_least, at_most) = match a > 0 {
                    true => (
                        below.map(|below| ceiling(below, a)),
                        above.map(|above| floor(above, a)),
                    ),
                    false => (
                        above.map(|above| ceiling(-above, -a)),
                        below.map(|below| floor(-below, -a)),
                    ),
                };
                self.narrow(
                    *place,
                    (
                        at_least.unwrap_or(-improvement::Layout::OPEN),
                        at_most.unwrap_or(improvement::Layout::OPEN),
                    ),
                )?;
            }

            match self.lines.sum(line) {
                Some((least, most)) if least > upper || most < lower => {
                    Err(completion::Ended::Empty)
                }
                Some(_) | None => Ok(()),
            }
        }

        // The box of the continuous column at the place met with the given one: empty when they do
        // not meet, else the change kept and the rows it can move due a reading.
        fn narrow(
            &mut self,
            place: usize,
            (lower, upper): (i128, i128),
        ) -> Result<(), completion::Ended> {
            let Some(held) = self.boxes.get(place).copied() else {
                return Ok(());
            };
            let next = (held.0.max(lower), held.1.min(upper));
            if next.0 > next.1 {
                return Err(completion::Ended::Empty);
            }
            if next == held {
                return Ok(());
            }
            self.trail.push((place, held));
            self.place(place, next);
            // A row can narrow another column, or prove itself unmet, only on the side its activity
            // moved towards, and only once its activity can pass that side.
            let (rose, fell) = (next.0 > held.0, next.1 < held.1);
            let Some(column) = self.part.column(place) else {
                return Ok(());
            };
            for (row, a) in self.layout.rows_of(column) {
                let Some(line) = self.part.line(*row) else {
                    continue;
                };
                let Some((least, most)) = self.lines.sum(line) else {
                    continue;
                };
                let (lower, upper) = self.layout.side(*row);
                let (up, down) = match *a > 0 {
                    true => (rose, fell),
                    false => (fell, rose),
                };
                if (up && most > upper) || (down && least < lower) {
                    self.due.insert(line);
                }
            }

            Ok(())
        }

        // The box at the place set as given, with each row's sums moved with it.
        fn place(&mut self, place: usize, next: (i128, i128)) {
            let Some(before) = self
                .boxes
                .get_mut(place)
                .map(|held| std::mem::replace(held, next))
            else {
                return;
            };
            let Some(column) = self.part.column(place) else {
                return;
            };
            let rows = self.layout.rows_of(column);
            self.touched = self
                .touched
                .saturating_add(u64::try_from(rows.len()).unwrap_or(u64::MAX));
            self.lines.shift(self.part, rows, before, next);
        }
    }

    pub(crate) mod due {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        // The rows due a reading, by their lines in the layout's part, as a set taken least first: each
        // is in it at most once, however often it is put in, and a flag per line says which are.
        #[derive(Clone, Debug)]
        pub(crate) struct Due {
            rows: BinaryHeap<Reverse<usize>>,
            queued: Vec<bool>,
        }

        impl Due {
            // The lines given, of a part of `height` lines.
            pub(crate) fn new(height: usize, rows: impl Iterator<Item = usize>) -> Due {
                let mut queued = vec![false; height];
                let rows = rows
                    .filter(|row| {
                        queued
                            .get_mut(*row)
                            .is_some_and(|flag| !std::mem::replace(flag, true))
                    })
                    .map(Reverse)
                    .collect();

                Due { rows, queued }
            }

            pub(crate) fn insert(&mut self, row: usize) {
                if let Some(flag) = self.queued.get_mut(row)
                    && !*flag
                {
                    *flag = true;
                    self.rows.push(Reverse(row));
                }
            }

            // The least row due, taken out.
            pub(crate) fn pop_first(&mut self) -> Option<usize> {
                let Reverse(row) = self.rows.pop()?;
                if let Some(flag) = self.queued.get_mut(row) {
                    *flag = false;
                }

                Some(row)
            }

            pub(crate) fn clear(&mut self) {
                for Reverse(row) in self.rows.drain() {
                    if let Some(flag) = self.queued.get_mut(row) {
                        *flag = false;
                    }
                }
            }
        }
    }

    pub(crate) mod lines {
        use crate::heur::completion;
        use crate::heur::improvement;

        // The rows that hold a continuous column, as a filling keeps them, by their lines in the
        // layout's part (`completion::Part`): each row's least and most activity over the continuous columns'
        // boxes with the integer columns at their values; none once an activity left i128, and the row
        // is then never read.
        #[derive(Clone, Debug)]
        pub(crate) struct Lines {
            sums: Vec<Option<(i128, i128)>>,
        }

        impl Lines {
            // Each row of a continuous column read once, with the entries read. `boxes` holds a box for
            // each continuous column, by its place in the part.
            pub(crate) fn read(
                layout: &improvement::Layout,
                part: &completion::Part,
                values: &[i128],
                boxes: &[(i128, i128)],
            ) -> (Lines, u64) {
                let mut touched = 0_u64;
                let sums = (0..part.height())
                    .map(|line| {
                        let terms = part.row(line).map_or(&[][..], |row| layout.terms(row));
                        touched =
                            touched.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));

                        terms
                            .iter()
                            .try_fold((0_i128, 0_i128), |(least, most), (id, a)| {
                                let (low, high) = match part.place(id.slot()) {
                                    Some(place) => Lines::ends(*a, *boxes.get(place)?)?,
                                    None => Lines::ends(
                                        *a,
                                        (*values.get(id.slot())?, *values.get(id.slot())?),
                                    )?,
                                };

                                Some((least.checked_add(low)?, most.checked_add(high)?))
                            })
                    })
                    .collect();

                (Lines { sums }, touched)
            }

            // A term's least and most over its column's box.
            pub(crate) fn ends(a: i64, (lower, upper): (i128, i128)) -> Option<(i128, i128)> {
                let (low, high) = (
                    i128::from(a).checked_mul(lower)?,
                    i128::from(a).checked_mul(upper)?,
                );

                Some((low.min(high), low.max(high)))
            }

            // The lines a side of which the boxes can pass, least first.
            pub(crate) fn due<'p>(
                &'p self,
                layout: &'p improvement::Layout,
                part: &'p completion::Part,
            ) -> impl Iterator<Item = usize> + 'p {
                self.sums
                    .iter()
                    .enumerate()
                    .filter(|(line, sum)| {
                        let Some(row) = part.row(*line) else {
                            return false;
                        };
                        let (lower, upper) = layout.side(row);

                        sum.is_some_and(|(least, most)| most > upper || least < lower)
                    })
                    .map(|(line, _)| line)
            }

            // The line's least and most activity.
            pub(crate) fn sum(&self, line: usize) -> Option<(i128, i128)> {
                self.sums.get(line).copied().flatten()
            }

            // The sums of a column's rows, each with the column's coefficient, moved with its box.
            pub(crate) fn shift(
                &mut self,
                part: &completion::Part,
                rows: &[(usize, i64)],
                before: (i128, i128),
                next: (i128, i128),
            ) {
                for (row, a) in rows {
                    let Some(sum) = part.line(*row).and_then(|line| self.sums.get_mut(line)) else {
                        continue;
                    };
                    *sum = sum.and_then(|(least, most)| {
                        let (was_low, was_high) = Lines::ends(*a, before)?;
                        let (low, high) = Lines::ends(*a, next)?;

                        Some((
                            least.checked_sub(was_low)?.checked_add(low)?,
                            most.checked_sub(was_high)?.checked_add(high)?,
                        ))
                    });
                }
            }
        }
    }
}
pub(crate) mod settling {
    //! Move an integer column to the end a held limit or the level's cost asks for when no row needs it where it stands, because a point found at an earlier level leaves a column that level gave no cost wherever the rows allowed, so it sits above a limit a later hold puts in force, or claims a worse value at this level than its witness has, and a pass that starts there gets no start, or spends its tries undoing that.

    use std::collections::BTreeMap;

    use milp_core::space::point;

    use crate::heur::improvement;

    // A whole point with its integer columns moved, one at a time, to an end of their boxes: a
    // column is moved when every row it lies in still holds with every other column where it is,
    // and every indicator record with it. A row the point already breaks need not hold after a
    // move, only be no further out on the side it is broken and not broken on the other, so moves
    // can mend a row a column at a time. A column that shares a row with a continuous column is
    // left alone, since the continuous columns were filled against it. A row's activity is read
    // once, on the first column tried in it or when the caller asks how far over it is, and kept as
    // columns move. Every entry read is counted.
    #[derive(Clone, Debug)]
    pub(crate) struct Settling<'a> {
        layout: &'a improvement::Layout,
        continuous: &'a [usize],
        values: Vec<i128>,
        // Each row's activity at the point; none for a row that holds a continuous column or whose
        // activity leaves i128.
        activities: BTreeMap<usize, Option<i128>>,
        moved: u64,
        read: u64,
    }

    impl<'a> Settling<'a> {
        pub(crate) fn new(
            layout: &'a improvement::Layout,
            continuous: &'a [usize],
            point: &point::Point,
        ) -> Settling<'a> {
            Settling {
                layout,
                continuous,
                values: point.values().iter().copied().map(i128::from).collect(),
                activities: BTreeMap::new(),
                moved: 0,
                read: 0,
            }
        }

        // How many columns moved so far.
        pub(crate) fn moved(&self) -> u64 {
            self.moved
        }

        // The entries read so far.
        pub(crate) fn read(&self) -> u64 {
            self.read
        }

        // The point as it stands; none when a value leaves 64 bits.
        pub(crate) fn point(&self) -> Option<point::Point> {
            self.values
                .iter()
                .map(|value| i64::try_from(*value).ok())
                .collect::<Option<Vec<i64>>>()
                .map(point::Point::new)
        }

        // The point's value under the costs, less the level's constant; none when it leaves i128.
        pub(crate) fn value(&self, costs: &[i64]) -> Option<i128> {
            costs
                .iter()
                .zip(&self.values)
                .try_fold(0_i128, |sum, (cost, value)| {
                    sum.checked_add(i128::from(*cost).checked_mul(*value)?)
                })
        }

        // How far the row's activity at the point is above its upper side, when it is; none for a
        // row within it and for a row that holds a continuous column, which the filling met.
        pub(crate) fn over(&mut self, row: usize) -> Option<i128> {
            let (_, upper) = self.layout.side(row);

            self.activity(row)?
                .checked_sub(upper)
                .filter(|over| *over > 0)
        }

        // Whether an integer column stands outside its box under the layout's limits.
        pub(crate) fn outside(&self) -> bool {
            self.strays().next().is_some()
        }

        // Each integer column outside its box moved to the nearer end of it, in column order, while
        // the entries read are within the limit.
        pub(crate) fn fit(&mut self, limit: u64) {
            let strays: Vec<(usize, i128)> = self.strays().collect();
            for (column, end) in strays {
                if self.read >= limit {
                    break;
                }
                self.shift(column, end);
            }
        }

        // Each column with a pull and off the end of its box the pull prefers, the lower for a
        // positive pull, moved to that end, largest pull first, then in column order, until the
        // moves have taken `excess` off what the pulls sum to at the point, or the entries read
        // reach the limit.
        pub(crate) fn run(
            &mut self,
            pulls: impl Iterator<Item = (usize, i64)>,
            excess: i128,
            limit: u64,
        ) {
            let mut order: Vec<(usize, i64, i128)> = pulls
                .filter(|(column, pull)| {
                    *pull != 0 && self.continuous.binary_search(column).is_err()
                })
                .filter_map(|(column, pull)| {
                    let (lower, upper) = self.layout.range(column);
                    let end = match pull > 0 {
                        true => lower,
                        false => upper,
                    };
                    let open = end <= i128::from(i64::MIN) || end >= i128::from(i64::MAX);

                    (!open && self.values.get(column).is_some_and(|value| *value != end))
                        .then_some((column, pull, end))
                })
                .collect();
            // The order is total, the column breaking every tie.
            order.sort_unstable_by(|(left, left_pull, _), (right, right_pull, _)| {
                right_pull
                    .unsigned_abs()
                    .cmp(&left_pull.unsigned_abs())
                    .then(left.cmp(right))
            });
            let mut left = excess;

            for (column, pull, end) in order {
                if left <= 0 || self.read >= limit {
                    break;
                }
                let before = self.values.get(column).copied().unwrap_or(end);
                if self.shift(column, end) {
                    left = left.saturating_add(
                        i128::from(pull).saturating_mul(end.saturating_sub(before)),
                    );
                }
            }
        }

        // The integer columns outside their boxes, each with the end of its box nearer to it; an
        // end at the edge of 64 bits is an open side, which no point sits at.
        fn strays(&self) -> impl Iterator<Item = (usize, i128)> + '_ {
            self.values
                .iter()
                .enumerate()
                .filter(|(column, _)| self.continuous.binary_search(column).is_err())
                .filter_map(|(column, value)| {
                    let (lower, upper) = self.layout.range(column);
                    let end = match *value {
                        value if value < lower => lower,
                        value if value > upper => upper,
                        _ => return None,
                    };
                    let open = end <= i128::from(i64::MIN) || end >= i128::from(i64::MAX);

                    (!open).then_some((column, end))
                })
        }

        // The row's activity at the point, read on the first call and kept.
        fn activity(&mut self, row: usize) -> Option<i128> {
            if let Some(known) = self.activities.get(&row) {
                return *known;
            }
            let terms = self.layout.terms(row);
            self.read = self
                .read
                .saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
            let activity = terms.iter().try_fold(0_i128, |sum, (id, a)| {
                if self.continuous.binary_search(&id.slot()).is_ok() {
                    return None;
                }
                sum.checked_add(i128::from(*a).checked_mul(*self.values.get(id.slot())?)?)
            });
            self.activities.insert(row, activity);

            activity
        }

        // The column at the end, when its rows and indicator records allow it; whether it moved.
        fn shift(&mut self, column: usize, end: i128) -> bool {
            let layout = self.layout;
            let Some(change) = self
                .values
                .get(column)
                .and_then(|value| end.checked_sub(*value))
            else {
                return false;
            };
            let rows = layout.rows_of(column);
            self.read = self
                .read
                .saturating_add(u64::try_from(rows.len()).unwrap_or(u64::MAX));
            let next: Option<Vec<(usize, i128)>> = rows
                .iter()
                .map(|(row, a)| {
                    let before = self.activity(*row)?;
                    let after = before.checked_add(i128::from(*a).checked_mul(change)?)?;
                    let (lower, upper) = layout.side(*row);

                    (lower.min(before) <= after && after <= upper.max(before))
                        .then_some((*row, after))
                })
                .collect();
            let recorded = (end < 1
                || layout
                    .forces(column)
                    .iter()
                    .all(|forced| self.values.get(*forced) == Some(&0)))
                && (end == 0
                    || layout
                        .forced_by(column)
                        .iter()
                        .all(|literal| self.values.get(*literal).is_some_and(|value| *value < 1)));
            let (Some(next), true) = (next, recorded) else {
                return false;
            };
            for (row, activity) in next {
                self.activities.insert(row, Some(activity));
            }
            if let Some(value) = self.values.get_mut(column) {
                *value = end;
            }
            self.moved = self.moved.saturating_add(1);

            true
        }
    }
}

use std::collections::BTreeMap;

use milp_core::model::{column, level, row};
use milp_core::space::point;

use crate::heur::improvement;

/// Exact continuous-column completion and integer-settling pass over a shared problem layout.
///
/// Holds integer columns fixed while propagating continuous-column rows, fixes remaining
/// continuous columns in pull order, and then settles out-of-box or over-limit integer columns (or
/// pulls toward a known witness objective value).
#[derive(Clone, Copy, Debug)]
pub struct Completion<'a> {
    layout: &'a improvement::Layout,
    part: &'a Part,
    level: level::Id,
    limited: &'a [(row::Id, i128)],
}

/// Output of [`Completion::run`], carrying the completed point (if any), work counters, and
/// termination status.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Completed {
    point: Option<point::Point>,
    touched: u64,
    prepared: u64,
    ended: Ended,
}

/// Termination classification returned in [`Completed::ended`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ended {
    /// Filled all continuous columns while leaving integer columns unchanged.
    Filled,
    /// Filled continuous columns and settled one or more integer columns toward bounds/limits.
    Settled,
    /// Input point width did not match the problem.
    Foreign,
    /// No integer-valued continuous completion satisfies rows, bounds, and indicators.
    Empty,
    /// Entry-read limit was exhausted before completion finished.
    Spent,
    /// An integer column or integer-only limited row could not be settled into feasibility.
    Broken,
    /// A continuous column had no feasible endpoint inside its finite bounds.
    Open,
}

/// Pre-indexed continuous-column subset of an [`improvement::Layout`] reused across completions.
#[derive(Clone, Debug)]
pub struct Part {
    width: usize,
    height: usize,
    continuous: Vec<usize>,
    // Each column's place among the continuous columns, by column slot; none for an integer one.
    places: Vec<Option<u32>>,
    rows: Vec<usize>,
    // Each row's place among the rows that hold a continuous column, by row slot.
    lines: Vec<Option<u32>>,
    // Each such row's continuous terms, as a run of `terms`.
    spans: Vec<(usize, usize)>,
    terms: Vec<(usize, i64)>,
}

impl<'a> Completion<'a> {
    /// Creates a completion runner using `layout` and its pre-built continuous `part` for `level`
    /// and upper-`limited` rows.
    pub fn new(
        layout: &'a improvement::Layout,
        part: &'a Part,
        level: level::Id,
        limited: &'a [(row::Id, i128)],
    ) -> Completion<'a> {
        Completion {
            layout,
            part,
            level,
            limited,
        }
    }

    /// Completes the continuous columns of `given` and settles integer columns within `limit`
    /// entry reads, optionally pulling objective excess down toward `witness`.
    pub fn run(&self, given: &point::Point, witness: Option<i128>, limit: u64) -> Completed {
        let mut filling = match filling::Filling::new(self.layout, self.part, given) {
            Ok(filling) => filling,
            Err((ended, prepared)) => return Completed::of(None, (0, prepared), ended),
        };
        let costs = improvement::Improvement::costs(self.layout.problem(), self.level);
        let prepared = filling.prepared().saturating_add(costs.len() as u64);
        let filled = self.fill(&mut filling, &costs, limit);
        let touched = filling.touched();
        let point = match filled {
            Ok(point) => point,
            Err(ended) => return Completed::of(None, (touched, prepared), ended),
        };
        let left = limit.saturating_sub(touched);
        let mut settling = settling::Settling::new(self.layout, filling.continuous(), &point);
        let prepared = prepared.saturating_add(point.values().len() as u64);
        settling.fit(left);
        for (row, _) in self.limited {
            if settling.read() >= left {
                return Completed::of(
                    None,
                    (touched.saturating_add(settling.read()), prepared),
                    Ended::Spent,
                );
            }
            if let Some(over) = settling.over(row.slot()) {
                let pulls = self.layout.terms(row.slot());
                settling.run(pulls.iter().map(|(id, a)| (id.slot(), *a)), over, left);
            }
        }
        let broken = settling.outside()
            || self
                .limited
                .iter()
                .any(|(row, _)| settling.over(row.slot()).is_some());
        if broken {
            let ended = match settling.read() >= left {
                true => Ended::Spent,
                false => Ended::Broken,
            };

            return Completed::of(
                None,
                (touched.saturating_add(settling.read()), prepared),
                ended,
            );
        }
        let constant = self
            .layout
            .problem()
            .objectives()
            .level(self.level)
            .map_or(0, |listed| listed.offset());
        let excess = witness
            .zip(settling.value(&costs))
            .and_then(|(witness, value)| value.checked_add(constant)?.checked_sub(witness));
        if let Some(excess) = excess.filter(|excess| *excess > 0) {
            settling.run(costs.iter().copied().enumerate(), excess, left);
        }
        let touched = touched.saturating_add(settling.read());

        match (settling.moved(), settling.point()) {
            (0, _) | (_, None) => Completed::of(Some(point), (touched, prepared), Ended::Filled),
            (_, Some(settled)) => Completed::of(Some(settled), (touched, prepared), Ended::Settled),
        }
    }

    fn fill(
        &self,
        filling: &mut filling::Filling<'_>,
        costs: &[i64],
        limit: u64,
    ) -> Result<point::Point, Ended> {
        filling.propagate(limit)?;
        for (column, pull) in self.order(filling, costs) {
            let (lower, upper) = filling.range(column).ok_or(Ended::Foreign)?;
            if lower == upper {
                continue;
            }
            let ends = match pull < 0 {
                true => [upper, lower],
                false => [lower, upper],
            };
            let mut held = false;
            for end in ends {
                // An end at the edge of 64 bits is an open side, which no point sits at.
                if end <= i128::from(i64::MIN) || end >= i128::from(i64::MAX) {
                    continue;
                }
                let mark = filling.mark();
                match filling.fix(column, end, limit) {
                    Ok(()) => {
                        held = true;
                        break;
                    }
                    Err(Ended::Empty) => filling.undo(mark),
                    Err(ended) => return Err(ended),
                }
            }
            if !held {
                return Err(Ended::Open);
            }
        }

        filling.point().ok_or(Ended::Open)
    }

    // The continuous columns with their pulls, largest pull first, then in column order. Reading
    // a column's rows for its pull is counted.
    fn order(&self, filling: &mut filling::Filling<'_>, costs: &[i64]) -> Vec<(usize, i64)> {
        // Each limited row's place in the caller's order, the first where it is listed twice.
        let places = self.limited.iter().enumerate().fold(
            BTreeMap::new(),
            |mut places, (place, (row, _))| {
                places.entry(row.slot()).or_insert(place);
                places
            },
        );
        let mut read = 0_usize;
        let mut order: Vec<(usize, i64)> = filling
            .continuous()
            .iter()
            .map(|column| {
                let cost = costs.get(*column).copied().unwrap_or(0);
                if cost != 0 || places.is_empty() {
                    return (*column, cost);
                }
                let rows = self.layout.rows_of(*column);
                read = read.saturating_add(rows.len());
                let pull = rows
                    .iter()
                    .filter_map(|(row, a)| Some((places.get(row)?, *a)))
                    .min_by_key(|(place, _)| **place)
                    .map_or(0, |(_, a)| a);

                (*column, pull)
            })
            .collect();
        filling.charge(read);
        // The order is total, the column breaking every tie.
        order.sort_unstable_by(|(left, left_pull), (right, right_pull)| {
            right_pull
                .unsigned_abs()
                .cmp(&left_pull.unsigned_abs())
                .then(left.cmp(right))
        });

        order
    }
}

impl Completed {
    /// Creates a completion result with zero preparation entries recorded.
    pub fn new(point: Option<point::Point>, touched: u64, ended: Ended) -> Completed {
        Completed {
            point,
            touched,
            prepared: 0,
            ended,
        }
    }

    /// Creates a completion result recording both `(touched, prepared)` entry counts.
    pub fn of(
        point: Option<point::Point>,
        (touched, prepared): (u64, u64),
        ended: Ended,
    ) -> Completed {
        Completed {
            point,
            touched,
            prepared,
            ended,
        }
    }

    /// Returns the completed point, if any.
    pub fn point(&self) -> Option<&point::Point> {
        self.point.as_ref()
    }

    /// Consumes this result and returns the completed point, if any.
    pub fn into_point(self) -> Option<point::Point> {
        self.point
    }

    /// Returns entries read during propagation and settling (charged against the limit).
    pub fn touched(&self) -> u64 {
        self.touched
    }

    /// Returns entries prepared before reading (tracked separately from the read cap).
    pub fn prepared(&self) -> u64 {
        self.prepared
    }

    /// Returns how completion terminated.
    pub fn ended(&self) -> Ended {
        self.ended
    }
}

impl Ended {
    /// Returns a stable lowercase label identifying this completion status.
    pub fn name(self) -> &'static str {
        match self {
            Ended::Filled => "filled",
            Ended::Settled => "settled",
            Ended::Foreign => "foreign",
            Ended::Empty => "empty",
            Ended::Spent => "spent",
            Ended::Broken => "broken",
            Ended::Open => "open",
        }
    }
}

impl Part {
    /// Indexes the continuous columns and continuous-bearing rows of `layout`.
    pub fn new(layout: &improvement::Layout) -> Part {
        let (width, height) = (layout.width(), layout.height());
        let continuous: Vec<usize> = layout
            .problem()
            .columns()
            .iter()
            .filter(|(_, listed)| listed.integrality() != column::Integrality::Integer)
            .map(|(id, _)| id.slot())
            .collect();
        let places = (0_u32..).zip(&continuous).fold(
            vec![None; width],
            |mut places: Vec<Option<u32>>, (place, column)| {
                if let Some(entry) = places.get_mut(*column) {
                    *entry = Some(place);
                }
                places
            },
        );
        let held = continuous
            .iter()
            .fold(vec![false; height], |mut held, column| {
                for (row, _) in layout.rows_of(*column) {
                    if let Some(entry) = held.get_mut(*row) {
                        *entry = true;
                    }
                }
                held
            });
        let rows: Vec<usize> = (0..height)
            .filter(|row| held.get(*row).copied().unwrap_or(false))
            .collect();
        let lines = (0_u32..).zip(&rows).fold(
            vec![None; height],
            |mut lines: Vec<Option<u32>>, (line, row)| {
                if let Some(entry) = lines.get_mut(*row) {
                    *entry = Some(line);
                }
                lines
            },
        );
        let (spans, terms) = rows.iter().fold(
            (Vec::with_capacity(rows.len()), Vec::new()),
            |(mut spans, mut terms): (Vec<(usize, usize)>, Vec<(usize, i64)>), row| {
                let first = terms.len();
                terms.extend(layout.terms(*row).iter().filter_map(|(id, a)| {
                    let place = places.get(id.slot()).copied().flatten()?;
                    Some((usize::try_from(place).ok()?, *a))
                }));
                spans.push((first, terms.len()));
                (spans, terms)
            },
        );

        Part {
            width,
            height,
            continuous,
            places,
            rows,
            lines,
            spans,
            terms,
        }
    }

    // Whether the part was laid out from a layout of this many columns and rows.
    pub(crate) fn fits(&self, layout: &improvement::Layout) -> bool {
        self.width == layout.width() && self.height == layout.height()
    }

    // The continuous columns, in column order.
    pub(crate) fn continuous(&self) -> &[usize] {
        &self.continuous
    }

    // The continuous column at a place.
    pub(crate) fn column(&self, place: usize) -> Option<usize> {
        self.continuous.get(place).copied()
    }

    // A column's place among the continuous columns; none for an integer column.
    pub(crate) fn place(&self, column: usize) -> Option<usize> {
        self.places
            .get(column)
            .copied()
            .flatten()
            .and_then(|place| usize::try_from(place).ok())
    }

    // How many rows hold a continuous column.
    pub(crate) fn height(&self) -> usize {
        self.rows.len()
    }

    // The row at a line, in row order.
    pub(crate) fn row(&self, line: usize) -> Option<usize> {
        self.rows.get(line).copied()
    }

    // A row's line among the rows that hold a continuous column; none for another row.
    pub(crate) fn line(&self, row: usize) -> Option<usize> {
        self.lines
            .get(row)
            .copied()
            .flatten()
            .and_then(|line| usize::try_from(line).ok())
    }

    // The line's continuous terms: each column's place and coefficient.
    pub(crate) fn terms(&self, line: usize) -> &[(usize, i64)] {
        self.spans
            .get(line)
            .and_then(|(first, end)| self.terms.get(*first..*end))
            .unwrap_or_default()
    }
}
