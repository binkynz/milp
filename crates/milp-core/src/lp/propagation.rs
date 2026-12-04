//! Activity-based domain propagation over node LP rows and problem rows.
//!
//! # References
//!
//! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.

pub mod activity {
    //! Reversible LP-free activity propagation over problem rows.
    //!
    //! # References
    //!
    //! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    pub mod lists {
        //! Compressed sparse row/adjacency list container.

        /// Flat contiguous storage holding one slice of items per zero-based slot.
        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        pub struct Lists<T> {
            starts: Vec<usize>,
            items: Vec<T>,
        }

        impl<T: Copy + Default> Lists<T> {
            /// Builds flat slot lists of capacity `width` from a two-pass `(slot, item)` iterator factory.
            ///
            /// Entries with `slot >= width` are ignored.
            pub fn of<I: Iterator<Item = (usize, T)>>(
                width: usize,
                pairs: impl Fn() -> I,
            ) -> Lists<T> {
                let counts = pairs().fold(vec![0_usize; width], |mut counts, (slot, _)| {
                    if let Some(count) = counts.get_mut(slot) {
                        *count = count.saturating_add(1);
                    }
                    counts
                });
                let starts: Vec<usize> = std::iter::once(0)
                    .chain(counts.iter().scan(0_usize, |sum, count| {
                        *sum = sum.saturating_add(*count);
                        Some(*sum)
                    }))
                    .collect();
                let total = starts.last().copied().unwrap_or(0);
                let (_, items) = pairs().fold(
                    (starts.clone(), vec![T::default(); total]),
                    |(mut next, mut items): (Vec<usize>, Vec<T>), (slot, item)| {
                        if let Some(at) = next.get_mut(slot) {
                            if let Some(entry) = items.get_mut(*at) {
                                *entry = item;
                            }
                            *at = at.saturating_add(1);
                        }
                        (next, items)
                    },
                );

                Lists { starts, items }
            }

            /// Builds flat slot lists group by group, calling `step` after placing each group so callers
            /// can meter and abort long constructions.
            ///
            /// Returns `None` at the first `step` returning `false`.
            pub fn stepped<I: Iterator<Item = (usize, T)>>(
                width: usize,
                groups: usize,
                group: impl Fn(usize) -> I,
                step: &mut dyn FnMut(u64) -> bool,
            ) -> Option<Lists<T>> {
                let counts = (0..groups).flat_map(&group).fold(
                    vec![0_usize; width],
                    |mut counts, (slot, _)| {
                        if let Some(count) = counts.get_mut(slot) {
                            *count = count.saturating_add(1);
                        }
                        counts
                    },
                );
                let starts: Vec<usize> = std::iter::once(0)
                    .chain(counts.iter().scan(0_usize, |sum, count| {
                        *sum = sum.saturating_add(*count);
                        Some(*sum)
                    }))
                    .collect();
                let total = starts.last().copied().unwrap_or(0);
                let mut next = starts.clone();
                let mut items = vec![T::default(); total];
                for at in 0..groups {
                    let placed = group(at).fold(0_u64, |placed, (slot, item)| {
                        if let Some(at) = next.get_mut(slot) {
                            if let Some(entry) = items.get_mut(*at) {
                                *entry = item;
                            }
                            *at = at.saturating_add(1);
                        }
                        placed.saturating_add(1)
                    });
                    if !step(placed) {
                        return None;
                    }
                }

                Some(Lists { starts, items })
            }

            /// Returns the slice stored for `slot`, or an empty slice if `slot` is out of range.
            pub fn get(&self, slot: usize) -> &[T] {
                let (Some(start), Some(end)) =
                    (self.starts.get(slot), self.starts.get(slot.wrapping_add(1)))
                else {
                    return &[];
                };

                self.items.get(*start..*end).unwrap_or(&[])
            }

            /// Returns the number of slots in this container.
            pub fn width(&self) -> usize {
                self.starts.len().saturating_sub(1)
            }

            /// Returns the total number of items across all slots.
            pub fn len(&self) -> usize {
                self.items.len()
            }

            /// Returns whether no items are stored in any slot.
            pub fn is_empty(&self) -> bool {
                self.items.is_empty()
            }
        }
    }

    pub(crate) mod engine {
        //! Activity-based bound propagation with infinite contributions counted.
        //!
        //! # References
        //!
        //! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
        //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

        use std::collections::BTreeMap;

        use crate::lp::propagation::activity::{self, layout, sum};
        use crate::model::{column, problem};

        impl<'a> activity::Activities<'a> {
            /// Computes how far `column` must rise above its current lower bound (capped at its upper
            /// bound) to close the largest lower-bound shortfall among its incident rows.
            pub fn help(&mut self, column: column::Id) -> i128 {
                let Some((l, u)) = self.range(column) else {
                    return 0;
                };
                let rows = self.layout.rows_of(column.slot());
                self.touched = self
                    .touched
                    .saturating_add(u64::try_from(rows.len()).unwrap_or(u64::MAX));
                let rise = rows
                    .iter()
                    .filter_map(|(row, a)| {
                        let shortfall = self.sums.get(*row)?.shortfall(self.layout.range(*row)?)?;
                        let a = i128::from(*a);
                        // A shortfall below the range wants a positive term to rise, one above it a
                        // negative term.
                        match (shortfall > 0 && a > 0) || (shortfall < 0 && a < 0) {
                            true => {
                                Some(-(-shortfall.saturating_abs()).div_euclid(a.saturating_abs()))
                            }
                            false => None,
                        }
                    })
                    .max()
                    .unwrap_or(0);

                rise.min(u.saturating_sub(l)).max(0)
            }

            /// Rewinds all column boxes and row activities back to `mark` and clears the propagation queue.
            pub fn undo(&mut self, mark: activity::Mark) {
                while self.trail.len() > mark.changes() {
                    let Some(entry) = self.trail.pop() else {
                        break;
                    };
                    self.put(entry.slot, entry.previous.wide());
                }
                self.queue.clear();
            }

            pub(super) fn of(
                problem: &'a problem::MipProblem,
                layout: layout::Layout<'a>,
                boxes: Vec<activity::Bounds>,
                rule: activity::Rule,
            ) -> activity::Activities<'a> {
                let terms = |row: usize| {
                    layout.terms(row).iter().map(|(column, a)| {
                        (
                            *a,
                            boxes
                                .get(column.slot())
                                .copied()
                                .map_or((0, 0), activity::Bounds::wide),
                            layout.kind(column.slot()),
                        )
                    })
                };
                let (sums, counts): (Vec<sum::Sum>, Vec<Count>) = match problem.boxed() {
                    true => (
                        (0..problem.rows().len())
                            .map(|row| sum::Sum::of(terms(row), rule))
                            .collect(),
                        Vec::new(),
                    ),
                    false => (0..problem.rows().len())
                        .map(|row| sum::Sum::of_free(terms(row), rule))
                        .unzip(),
                };

                activity::Activities::assembled(problem, layout, (boxes, sums, counts), rule)
            }

            pub(super) fn sums(
                problem: &problem::MipProblem,
                (layout, boxes): (&layout::Layout<'a>, &[activity::Bounds]),
                rule: activity::Rule,
                step: &mut dyn FnMut(u64) -> bool,
            ) -> Option<(Vec<sum::Sum>, Vec<Count>)> {
                let terms = |row: usize| {
                    layout.terms(row).iter().map(|(column, a)| {
                        (
                            *a,
                            boxes
                                .get(column.slot())
                                .copied()
                                .map_or((0, 0), activity::Bounds::wide),
                            layout.kind(column.slot()),
                        )
                    })
                };
                let read = |row: usize| u64::try_from(layout.terms(row).len()).unwrap_or(u64::MAX);

                match problem.boxed() {
                    true => (0..problem.rows().len())
                        .map(|row| {
                            let sum = sum::Sum::of(terms(row), rule);
                            step(read(row)).then_some(sum)
                        })
                        .collect::<Option<Vec<sum::Sum>>>()
                        .map(|sums| (sums, Vec::new())),
                    false => (0..problem.rows().len())
                        .map(|row| {
                            let summed = sum::Sum::of_free(terms(row), rule);
                            step(read(row)).then_some(summed)
                        })
                        .collect::<Option<Vec<(sum::Sum, Count)>>>()
                        .map(|summed| summed.into_iter().unzip()),
                }
            }

            pub(super) fn assembled(
                problem: &'a problem::MipProblem,
                layout: layout::Layout<'a>,
                (boxes, sums, counts): (Vec<activity::Bounds>, Vec<sum::Sum>, Vec<Count>),
                rule: activity::Rule,
            ) -> activity::Activities<'a> {
                // The layout reads every row's terms once and the sums once more.
                let nonzeros: usize = problem
                    .rows()
                    .iter()
                    .map(|(_, row)| row.terms().len())
                    .sum::<usize>()
                    .saturating_mul(2);
                let unmet = sums
                    .iter()
                    .zip(layout.ranges())
                    .filter(|(sum, range)| sum.shortfall(**range) != Some(0))
                    .count();

                activity::Activities {
                    layout,
                    rule,
                    boxes,
                    sums,
                    counts,
                    trail: Vec::new(),
                    queue: activity::Queue::every(problem.rows().len()),
                    slacks: BTreeMap::new(),
                    unmet,
                    touched: u64::try_from(nonzeros).unwrap_or(u64::MAX),
                }
            }

            pub(super) fn read(&mut self, slot: usize) -> activity::Verdict {
                if !self.counts.is_empty() {
                    return Counted::new(self).read(slot);
                }
                let (
                    Some((lower, upper)),
                    Some(sum::Exact {
                        least, most, span, ..
                    }),
                ) = (
                    self.layout.range(slot),
                    self.sums.get(slot).copied().and_then(sum::Sum::exact),
                )
                else {
                    return activity::Verdict::Holds;
                };
                if least > upper || most < lower {
                    return activity::Verdict::Empty;
                }
                let narrow = |slack: Option<i128>| slack.is_some_and(|slack| slack < span);
                let (up, down) = (
                    upper < layout::Layout::OPEN && narrow(upper.checked_sub(least)),
                    lower > -layout::Layout::OPEN && narrow(most.checked_sub(lower)),
                );
                if !up && !down {
                    return activity::Verdict::Holds;
                }
                // A long row is read again only once a slack has halved since its last reading.
                if self.rule == activity::Rule::Production && self.layout.long(slot) {
                    let slack = activity::RowSlack {
                        upper: upper.saturating_sub(least),
                        lower: most.saturating_sub(lower),
                    };
                    let halved = match self.slacks.get(&slot).copied() {
                        Some(then) => {
                            (up && slack.upper.saturating_mul(2) <= then.upper)
                                || (down && slack.lower.saturating_mul(2) <= then.lower)
                        }
                        None => true,
                    };
                    if !halved {
                        return activity::Verdict::Holds;
                    }
                    self.slacks.insert(slot, slack);
                }
                let terms = self.layout.terms(slot);
                self.touched = self
                    .touched
                    .saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                let mut width = 0_i128;
                let (up_slack, down_slack) = (
                    up.then(|| upper.checked_sub(least)).flatten(),
                    down.then(|| most.checked_sub(lower)).flatten(),
                );

                for (column, a) in terms {
                    let slot_of = column.slot();
                    let Some((l, u)) = self.boxes.get(slot_of).copied().map(activity::Bounds::wide)
                    else {
                        continue;
                    };
                    let kind = self.layout.kind(slot_of);
                    let term = sum::Term::new(*a, (l, u), kind);
                    let next = match term.fits(down_slack, up_slack) {
                        true => (l, u),
                        false => {
                            term.narrowed(down.then_some(lower), up.then_some(upper), (least, most))
                        }
                    };
                    let next = match sum::Sum::kept(kind, (l, u), next, self.rule) {
                        true => next,
                        false => (l, u),
                    };
                    if next != (l, u)
                        && self.narrow(slot_of, next, Some(slot)) == activity::Verdict::Empty
                    {
                        return activity::Verdict::Empty;
                    }
                    width =
                        width.max(sum::Sum::width(*a, next, kind, self.rule).unwrap_or(i128::MAX));
                }
                if let Some(sum) = self.sums.get_mut(slot) {
                    *sum = sum.spanned(width);
                }

                activity::Verdict::Holds
            }

            pub(crate) fn narrow(
                &mut self,
                slot: usize,
                (lower, upper): (i128, i128),
                cause: Option<usize>,
            ) -> activity::Verdict {
                let Some(held) = self.boxes.get(slot).copied() else {
                    return activity::Verdict::Holds;
                };
                let (l, u) = held.wide();
                let next = (l.max(lower), u.min(upper));
                if next.0 > next.1 {
                    return activity::Verdict::Empty;
                }
                if next == (l, u) {
                    return activity::Verdict::Holds;
                }
                self.trail.push(activity::TrailEntry {
                    slot,
                    previous: held,
                    cause,
                });
                self.put(slot, next);
                for (row, _) in self.layout.rows_of(slot) {
                    self.queue.insert(*row);
                }

                activity::Verdict::Holds
            }

            fn put(&mut self, slot: usize, next: (i128, i128)) {
                let Some(before) = self.boxes.get(slot).copied().map(activity::Bounds::wide) else {
                    return;
                };
                if let Some(entry) = self.boxes.get_mut(slot) {
                    *entry = activity::Bounds::of(next);
                }
                let kind = self.layout.kind(slot);
                let rows = self.layout.rows_of(slot);
                self.touched = self
                    .touched
                    .saturating_add(u64::try_from(rows.len()).unwrap_or(u64::MAX));
                let kept = before.0 == next.0;
                let free = !self.counts.is_empty();
                for (row, a) in rows {
                    let Some(sum) = self.sums.get_mut(*row) else {
                        continue;
                    };
                    let moved = match free {
                        false => sum.moved(*a, before, next, kind, self.rule),
                        true => {
                            let Some(count) = self.counts.get_mut(*row) else {
                                continue;
                            };
                            let (moved, counted) =
                                sum.moved_free(*count, *a, before, next, kind, self.rule);
                            *count = counted;
                            moved
                        }
                    };
                    if kept && moved.exact().is_some() == sum.exact().is_some() {
                        *sum = moved;
                        continue;
                    }
                    let Some(range) = self.layout.range(*row) else {
                        continue;
                    };
                    let was = sum.shortfall(range) == Some(0);
                    *sum = moved;
                    let is = sum.shortfall(range) == Some(0);
                    self.unmet = match (was, is) {
                        (true, false) => self.unmet.saturating_add(1),
                        (false, true) => self.unmet.saturating_sub(1),
                        _ => self.unmet,
                    };
                }
            }
        }

        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub(crate) struct Count {
            least: u32,
            most: u32,
        }

        impl Count {
            pub(crate) const ZERO: Count = Count { least: 0, most: 0 };

            pub(crate) fn least(self) -> u32 {
                self.least
            }

            pub(crate) fn most(self) -> u32 {
                self.most
            }

            pub(crate) fn moved(
                self,
                (old_low, old_high): (Option<i128>, Option<i128>),
                (new_low, new_high): (Option<i128>, Option<i128>),
            ) -> Count {
                let shift = |count: u32, old: Option<i128>, new: Option<i128>| {
                    count
                        .saturating_sub(u32::from(old.is_none()))
                        .saturating_add(u32::from(new.is_none()))
                };

                Count {
                    least: shift(self.least, old_low, new_low),
                    most: shift(self.most, old_high, new_high),
                }
            }
        }

        struct Counted<'s, 'a> {
            activities: &'s mut activity::Activities<'a>,
        }

        impl<'s, 'a> Counted<'s, 'a> {
            fn new(activities: &'s mut activity::Activities<'a>) -> Counted<'s, 'a> {
                Counted { activities }
            }

            fn read(&mut self, slot: usize) -> activity::Verdict {
                let (Some((lower, upper)), Some(sum::Exact { least, most, .. })) = (
                    self.activities.layout.range(slot),
                    self.activities
                        .sums
                        .get(slot)
                        .copied()
                        .and_then(sum::Sum::exact),
                ) else {
                    return activity::Verdict::Holds;
                };
                let count = self.activities.count(slot);
                if (count.least() == 0 && least > upper) || (count.most() == 0 && most < lower) {
                    return activity::Verdict::Empty;
                }
                let up = upper < layout::Layout::OPEN && count.least() <= 1;
                let down = lower > -layout::Layout::OPEN && count.most() <= 1;
                if !up && !down {
                    return activity::Verdict::Holds;
                }
                let terms = self.activities.layout.terms(slot);
                self.activities.touched = self
                    .activities
                    .touched
                    .saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                let limit = i128::from(milp_simplex::column::Bounds::LIMIT);
                let mut width = 0_i128;

                for (column, a) in terms {
                    let slot_of = column.slot();
                    let Some((l, u)) = self
                        .activities
                        .boxes
                        .get(slot_of)
                        .copied()
                        .map(activity::Bounds::wide)
                    else {
                        continue;
                    };
                    let Some((low, high)) = sum::Sum::parts(*a, (l, u)) else {
                        continue;
                    };
                    let rest = |count: u32, part: Option<i128>, sum: i128| match (count, part) {
                        (0, Some(part)) => sum.checked_sub(part),
                        (1, None) => Some(sum),
                        _ => None,
                    };
                    let kind = self.activities.layout.kind(slot_of);
                    let term = sum::Term::new(*a, (l, u), kind);
                    let (from, to) = term.narrowed_by(
                        down.then_some(lower),
                        up.then_some(upper),
                        (
                            rest(count.least(), low, least),
                            rest(count.most(), high, most),
                        ),
                    );
                    let next = (
                        match activity::Bounds::free(l) && from.abs() > limit {
                            true => l,
                            false => from,
                        },
                        match activity::Bounds::free(u) && to.abs() > limit {
                            true => u,
                            false => to,
                        },
                    );
                    let bounded = (activity::Bounds::free(l) && next.0 != l)
                        || (activity::Bounds::free(u) && next.1 != u);
                    let next =
                        match bounded || sum::Sum::kept(kind, (l, u), next, self.activities.rule) {
                            true => next,
                            false => (l, u),
                        };
                    if next != (l, u)
                        && self.activities.narrow(slot_of, next, Some(slot))
                            == activity::Verdict::Empty
                    {
                        return activity::Verdict::Empty;
                    }
                    width = width.max(
                        sum::Sum::width(*a, next, kind, self.activities.rule).unwrap_or(i128::MAX),
                    );
                }
                if let Some(sum) = self.activities.sums.get_mut(slot) {
                    *sum = sum.spanned(width);
                }

                activity::Verdict::Holds
            }
        }
    }
    pub(crate) mod layout {
        //! Read once what propagation never changes, the rows each column lies in and the boxes and ranges under the caller's limits, held flat, because every bound change reads them again.

        use milp_simplex::row as engine_row;

        use crate::lp::boxes;
        use crate::lp::propagation::activity::{self, lists};
        use crate::model::{column, problem, row};

        #[derive(Clone, Debug)]
        pub(crate) struct Layout<'a> {
            problem: &'a problem::MipProblem,
            ranges: Vec<(i128, i128)>,
            rows_of: lists::Lists<(usize, i64)>,
            kinds: Vec<column::Integrality>,
        }

        impl<'a> Layout<'a> {
            pub(crate) const OPEN: i128 = i128::MAX / 4;
            const LONG: usize = 64;

            pub(crate) fn new(
                problem: &'a problem::MipProblem,
                rows: &[(row::Id, i128)],
                columns: &[(column::Id, i128)],
            ) -> (Layout<'a>, Vec<activity::Bounds>) {
                Layout::capped(problem, (rows, columns), Layout::lists(problem))
            }

            pub(crate) fn stepped(
                problem: &'a problem::MipProblem,
                rows: &[(row::Id, i128)],
                columns: &[(column::Id, i128)],
                step: &mut dyn FnMut(u64) -> bool,
            ) -> Option<(Layout<'a>, Vec<activity::Bounds>)> {
                let rows_of = lists::Lists::stepped(
                    problem.columns().len(),
                    problem.rows().len(),
                    |slot| {
                        Layout::row_terms(problem, slot)
                            .iter()
                            .map(move |(column, a)| (column.slot(), (slot, *a)))
                    },
                    step,
                )?;

                Some(Layout::capped(problem, (rows, columns), rows_of))
            }

            pub(crate) fn within(
                problem: &'a problem::MipProblem,
                held: &boxes::Boxes,
            ) -> (Layout<'a>, Vec<activity::Bounds>) {
                let met = |(lower, upper): (i128, i128),
                           sides: Option<(column::Side, column::Side)>| {
                    let Some((low, high)) = sides else {
                        return (lower, upper);
                    };

                    (
                        match low {
                            column::Side::Finite(low) => lower.max(i128::from(low)),
                            column::Side::Free => lower,
                        },
                        match high {
                            column::Side::Finite(high) => upper.min(i128::from(high)),
                            column::Side::Free => upper,
                        },
                    )
                };

                Layout::of(
                    problem,
                    |slot, range| {
                        met(
                            range,
                            held.problem_column_sides(column::Id::new(
                                u32::try_from(slot).unwrap_or(u32::MAX),
                            )),
                        )
                    },
                    |slot, range| {
                        met(
                            range,
                            held.problem_row_sides(row::Id::new(
                                u32::try_from(slot).unwrap_or(u32::MAX),
                            )),
                        )
                    },
                    Layout::lists(problem),
                )
            }

            pub(crate) fn problem(&self) -> &'a problem::MipProblem {
                self.problem
            }

            pub(crate) fn range(&self, row: usize) -> Option<(i128, i128)> {
                self.ranges.get(row).copied()
            }

            pub(crate) fn ranges(&self) -> &[(i128, i128)] {
                &self.ranges
            }

            pub(crate) fn terms(&self, row: usize) -> &'a [(column::Id, i64)] {
                Layout::row_terms(self.problem, row)
            }

            pub(crate) fn long(&self, row: usize) -> bool {
                self.terms(row).len() > Layout::LONG
            }

            pub(crate) fn rows_of(&self, column: usize) -> &[(usize, i64)] {
                self.rows_of.get(column)
            }

            pub(crate) fn kind(&self, column: usize) -> column::Integrality {
                self.kinds
                    .get(column)
                    .copied()
                    .unwrap_or(column::Integrality::Continuous)
            }

            fn capped(
                problem: &'a problem::MipProblem,
                (rows, columns): (&[(row::Id, i128)], &[(column::Id, i128)]),
                rows_of: lists::Lists<(usize, i64)>,
            ) -> (Layout<'a>, Vec<activity::Bounds>) {
                let column_caps = Layout::caps(
                    columns.iter().map(|(id, cap)| (id.slot(), *cap)),
                    problem.columns().len(),
                );
                let row_caps = Layout::caps(
                    rows.iter().map(|(id, cap)| (id.slot(), *cap)),
                    problem.rows().len(),
                );

                Layout::of(
                    problem,
                    |slot, (lower, upper)| {
                        let cap = column_caps
                            .get(slot)
                            .copied()
                            .flatten()
                            .map_or(upper, |cap| upper.min(cap));
                        (lower, cap.max(lower))
                    },
                    |slot, (lower, upper)| {
                        let upper = row_caps
                            .get(slot)
                            .copied()
                            .flatten()
                            .map_or(upper, |cap| upper.min(cap));
                        (lower, upper)
                    },
                    rows_of,
                )
            }

            fn lists(problem: &problem::MipProblem) -> lists::Lists<(usize, i64)> {
                lists::Lists::of(problem.columns().len(), || {
                    problem.rows().iter().flat_map(|(id, listed)| {
                        listed
                            .terms()
                            .iter()
                            .map(move |(column, a)| (column.slot(), (id.slot(), *a)))
                    })
                })
            }

            fn of(
                problem: &'a problem::MipProblem,
                column: impl Fn(usize, (i128, i128)) -> (i128, i128),
                row: impl Fn(usize, (i128, i128)) -> (i128, i128),
                rows_of: lists::Lists<(usize, i64)>,
            ) -> (Layout<'a>, Vec<activity::Bounds>) {
                let boxes: Vec<activity::Bounds> = problem
                    .columns()
                    .iter()
                    .map(|(id, listed)| {
                        activity::Bounds::of(column(
                            id.slot(),
                            (
                                i128::from(
                                    listed
                                        .lower()
                                        .finite()
                                        .unwrap_or(activity::Bounds::FREE_LOWER),
                                ),
                                i128::from(
                                    listed
                                        .upper()
                                        .finite()
                                        .unwrap_or(activity::Bounds::FREE_UPPER),
                                ),
                            ),
                        ))
                    })
                    .collect();
                let ranges: Vec<(i128, i128)> = problem
                    .rows()
                    .iter()
                    .map(|(id, listed)| {
                        let range = match listed.range() {
                            engine_row::Range::AtMost(upper) => (-Layout::OPEN, i128::from(upper)),
                            engine_row::Range::AtLeast(lower) => (i128::from(lower), Layout::OPEN),
                            engine_row::Range::Between(between) => {
                                (i128::from(between.lower()), i128::from(between.upper()))
                            }
                            engine_row::Range::Equal(value) => {
                                (i128::from(value), i128::from(value))
                            }
                        };

                        row(id.slot(), range)
                    })
                    .collect();
                let kinds: Vec<column::Integrality> = problem
                    .columns()
                    .iter()
                    .map(|(_, listed)| listed.integrality())
                    .collect();

                (
                    Layout {
                        problem,
                        ranges,
                        rows_of,
                        kinds,
                    },
                    boxes,
                )
            }

            fn caps(
                limits: impl Iterator<Item = (usize, i128)>,
                width: usize,
            ) -> Vec<Option<i128>> {
                limits.fold(
                    vec![None; width],
                    |mut caps: Vec<Option<i128>>, (slot, cap)| {
                        if let Some(entry) = caps.get_mut(slot) {
                            *entry = Some(entry.map_or(cap, |held: i128| held.min(cap)));
                        }
                        caps
                    },
                )
            }

            fn row_terms(problem: &problem::MipProblem, row: usize) -> &[(column::Id, i64)] {
                problem
                    .rows()
                    .get(row::Id::new(u32::try_from(row).unwrap_or(u32::MAX)))
                    .map_or(&[][..], |listed| listed.terms())
            }
        }
    }
    pub(crate) mod sum {
        //! Activity-based bound propagation.
        //!
        //! # References
        //!
        //! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
        //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

        use std::cmp::Ordering;

        use crate::lp::propagation;
        use crate::lp::propagation::activity::{self, engine};
        use crate::model::column;

        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(align(64))]
        pub(crate) struct Sum {
            least: i128,
            most: i128,
            base: i128,
            span: i128,
        }

        impl Sum {
            const WIDE: Sum = Sum {
                least: 0,
                most: 0,
                base: 0,
                span: -1,
            };

            const SHARE: i128 = 2;

            pub(crate) fn of(
                mut terms: impl Iterator<Item = (i64, (i128, i128), column::Integrality)>,
                rule: activity::Rule,
            ) -> Sum {
                terms
                    .try_fold(
                        (0_i128, 0_i128, 0_i128, 0_i128),
                        |(least, most, base, span), (a, (l, u), kind)| {
                            let (low, high) = Sum::term(a, (l, u))?;
                            let width = Sum::width(a, (l, u), kind, rule)?;

                            Some((
                                least.checked_add(low)?,
                                most.checked_add(high)?,
                                base.checked_add(i128::from(a).checked_mul(l)?)?,
                                span.max(width),
                            ))
                        },
                    )
                    .map_or(Sum::WIDE, |(least, most, base, span)| Sum {
                        least,
                        most,
                        base,
                        span,
                    })
            }

            pub(crate) fn moved(
                self,
                a: i64,
                from: (i128, i128),
                to: (i128, i128),
                kind: column::Integrality,
                rule: activity::Rule,
            ) -> Sum {
                let Some(Exact {
                    least,
                    most,
                    base,
                    span,
                }) = self.exact()
                else {
                    return Sum::WIDE;
                };
                let shifted = || {
                    let (old_low, old_high) = Sum::term(a, from)?;
                    let (new_low, new_high) = Sum::term(a, to)?;
                    let width = Sum::width(a, to, kind, rule)?;

                    Some(Sum {
                        least: least.checked_sub(old_low)?.checked_add(new_low)?,
                        most: most.checked_sub(old_high)?.checked_add(new_high)?,
                        base: base
                            .checked_add(i128::from(a).checked_mul(to.0.checked_sub(from.0)?)?)?,
                        span: span.max(width),
                    })
                };

                shifted().unwrap_or(Sum::WIDE)
            }

            pub(crate) fn spanned(self, span: i128) -> Sum {
                match self.exact() {
                    Some(Exact {
                        least, most, base, ..
                    }) => Sum {
                        least,
                        most,
                        base,
                        span,
                    },
                    None => Sum::WIDE,
                }
            }

            pub(crate) fn width(
                a: i64,
                (l, u): (i128, i128),
                kind: column::Integrality,
                rule: activity::Rule,
            ) -> Option<i128> {
                let a = i128::from(a).checked_abs()?;
                let range = u.checked_sub(l)?;

                match (kind, rule) {
                    (column::Integrality::Integer, _) | (_, activity::Rule::Thorough) => {
                        a.checked_mul(range)
                    }
                    (column::Integrality::Continuous, activity::Rule::Production) => {
                        a.checked_mul(range.checked_sub(range.checked_div(Sum::SHARE)?)?)
                    }
                }
            }

            pub(crate) fn kept(
                kind: column::Integrality,
                (l, u): (i128, i128),
                (lower, upper): (i128, i128),
                rule: activity::Rule,
            ) -> bool {
                lower > upper
                    || kind == column::Integrality::Integer
                    || rule == activity::Rule::Thorough
                    || (u - l)
                        .saturating_sub(upper - lower)
                        .saturating_mul(Sum::SHARE)
                        >= u - l
            }

            pub(crate) fn shortfall(self, (lower, upper): (i128, i128)) -> Option<i128> {
                match self.exact() {
                    Some(Exact { base, .. }) if base < lower => Some(lower - base),
                    Some(Exact { base, .. }) if base > upper => Some(upper - base),
                    Some(_) => Some(0),
                    None => None,
                }
            }

            pub(crate) fn exact(self) -> Option<Exact> {
                (self.span >= 0).then_some(Exact {
                    least: self.least,
                    most: self.most,
                    base: self.base,
                    span: self.span,
                })
            }

            pub(crate) fn of_free(
                mut terms: impl Iterator<Item = (i64, (i128, i128), column::Integrality)>,
                rule: activity::Rule,
            ) -> (Sum, engine::Count) {
                terms
                    .try_fold(
                        (0_i128, 0_i128, 0_i128, 0_i128, engine::Count::ZERO),
                        |(least, most, base, span, count), (a, (l, u), kind)| {
                            let parts = Sum::parts(a, (l, u))?;
                            let width = Sum::width(a, (l, u), kind, rule)?;
                            let (low, high) = parts;

                            Some((
                                least.checked_add(low.unwrap_or(0))?,
                                most.checked_add(high.unwrap_or(0))?,
                                base.checked_add(i128::from(a).checked_mul(Sum::finite(l))?)?,
                                span.max(width),
                                count.moved((Some(0), Some(0)), parts),
                            ))
                        },
                    )
                    .map_or(
                        (Sum::WIDE, engine::Count::ZERO),
                        |(least, most, base, span, count)| {
                            (
                                Sum {
                                    least,
                                    most,
                                    base,
                                    span,
                                },
                                count,
                            )
                        },
                    )
            }

            pub(crate) fn moved_free(
                self,
                count: engine::Count,
                a: i64,
                from: (i128, i128),
                to: (i128, i128),
                kind: column::Integrality,
                rule: activity::Rule,
            ) -> (Sum, engine::Count) {
                let Some(Exact {
                    least,
                    most,
                    base,
                    span,
                }) = self.exact()
                else {
                    return (Sum::WIDE, count);
                };
                let shifted = || {
                    let (old_low, old_high) = Sum::parts(a, from)?;
                    let (new_low, new_high) = Sum::parts(a, to)?;
                    let width = Sum::width(a, to, kind, rule)?;
                    let moved = Sum::finite(to.0).checked_sub(Sum::finite(from.0))?;

                    Some((
                        Sum {
                            least: least
                                .checked_sub(old_low.unwrap_or(0))?
                                .checked_add(new_low.unwrap_or(0))?,
                            most: most
                                .checked_sub(old_high.unwrap_or(0))?
                                .checked_add(new_high.unwrap_or(0))?,
                            base: base.checked_add(i128::from(a).checked_mul(moved)?)?,
                            span: span.max(width),
                        },
                        count.moved((old_low, old_high), (new_low, new_high)),
                    ))
                };

                shifted().unwrap_or((Sum::WIDE, count))
            }

            pub(crate) fn parts(
                a: i64,
                (l, u): (i128, i128),
            ) -> Option<(Option<i128>, Option<i128>)> {
                let wide = i128::from(a);
                let at = |end: i128| match activity::Bounds::free(end) {
                    true => Some(None),
                    false => wide.checked_mul(end).map(Some),
                };
                let (low, high) = (at(l)?, at(u)?);

                Some(match wide.cmp(&0) {
                    Ordering::Greater => (low, high),
                    Ordering::Less => (high, low),
                    Ordering::Equal => (Some(0), Some(0)),
                })
            }

            fn finite(end: i128) -> i128 {
                match activity::Bounds::free(end) {
                    true => 0,
                    false => end,
                }
            }

            fn term(a: i64, (l, u): (i128, i128)) -> Option<(i128, i128)> {
                let a = i128::from(a);
                let (low, high) = (a.checked_mul(l)?, a.checked_mul(u)?);

                Some(match a > 0 {
                    true => (low, high),
                    false => (high, low),
                })
            }
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) struct Exact {
            pub(crate) least: i128,
            pub(crate) most: i128,
            pub(crate) base: i128,
            pub(crate) span: i128,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(crate) struct Term {
            a: i64,
            bounds: (i128, i128),
            kind: column::Integrality,
        }

        impl Term {
            pub(crate) fn new(a: i64, bounds: (i128, i128), kind: column::Integrality) -> Term {
                Term { a, bounds, kind }
            }

            pub(crate) fn fits(&self, lower: Option<i128>, upper: Option<i128>) -> bool {
                let (l, u) = self.bounds;
                let Some(width) = u
                    .checked_sub(l)
                    .and_then(|range| i128::from(self.a).checked_abs()?.checked_mul(range))
                else {
                    return false;
                };

                lower.is_none_or(|slack| slack >= width) && upper.is_none_or(|slack| slack >= width)
            }

            pub(crate) fn narrowed(
                &self,
                lower: Option<i128>,
                upper: Option<i128>,
                (least, most): (i128, i128),
            ) -> (i128, i128) {
                let (l, u) = self.bounds;
                let wide = i128::from(self.a);
                let (low, high) = match wide > 0 {
                    true => (wide.saturating_mul(l), wide.saturating_mul(u)),
                    false => (wide.saturating_mul(u), wide.saturating_mul(l)),
                };

                self.narrowed_by(
                    lower,
                    upper,
                    (least.checked_sub(low), most.checked_sub(high)),
                )
            }

            pub(crate) fn narrowed_by(
                &self,
                lower: Option<i128>,
                upper: Option<i128>,
                (rest_least, rest_most): (Option<i128>, Option<i128>),
            ) -> (i128, i128) {
                let (l, u) = self.bounds;
                let kind = self.kind;
                let wide = i128::from(self.a);
                let from_upper = rest_least
                    .zip(upper)
                    .and_then(|(rest, upper)| upper.checked_sub(rest));
                let from_lower = rest_most
                    .zip(lower)
                    .and_then(|(rest, lower)| lower.checked_sub(rest));
                let (from, to) = match wide > 0 {
                    true => (
                        from_lower.map(|bound| propagation::Rounding::up(bound, wide, kind)),
                        from_upper.map(|bound| propagation::Rounding::down(bound, wide, kind)),
                    ),
                    false => (
                        from_upper.map(|bound| propagation::Rounding::up(bound, wide, kind)),
                        from_lower.map(|bound| propagation::Rounding::down(bound, wide, kind)),
                    ),
                };

                (l.max(from.unwrap_or(l)), u.min(to.unwrap_or(u)))
            }
        }
    }

    use std::collections::BTreeMap;

    use milp_simplex::bound;

    use crate::lp::boxes;
    use crate::model::{column, problem, row};

    /// Reversible, LP-free activity-based bound propagator over a [`problem::MipProblem`].
    ///
    /// Maintains exact `i128` row min/max activities (and free-side contribution counts when columns
    /// have unbounded sides), schedules affected rows in canonical row order via [`Queue`], and
    /// supports speculative probing via [`Activities::mark`] and [`Activities::undo`].
    #[derive(Clone, Debug)]
    pub struct Activities<'a> {
        layout: layout::Layout<'a>,
        rule: Rule,
        boxes: Vec<Bounds>,
        sums: Vec<sum::Sum>,
        counts: Vec<engine::Count>,
        trail: Vec<TrailEntry>,
        queue: Queue,
        // The slacks of each long row at its last reading, the only rows whose slacks are read.
        slacks: BTreeMap<usize, RowSlack>,
        unmet: usize,
        touched: u64,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct TrailEntry {
        pub(crate) slot: usize,
        pub(crate) previous: Bounds,
        pub(crate) cause: Option<usize>,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct RowSlack {
        pub(crate) upper: i128,
        pub(crate) lower: i128,
    }

    impl<'a> Activities<'a> {
        /// Builds an activity propagator over `problem` with optional upper limits on `rows` and
        /// `columns` under [`Rule::Production`].
        pub fn new(
            problem: &'a problem::MipProblem,
            rows: &[(row::Id, i128)],
            columns: &[(column::Id, i128)],
        ) -> Activities<'a> {
            let (layout, boxes) = layout::Layout::new(problem, rows, columns);

            Activities::of(problem, layout, boxes, Rule::Production)
        }

        /// Builds the same propagator as [`Activities::new`], calling `step` after each row with the
        /// entries read so a caller can meter and abort long builds.
        ///
        /// Returns `None` at the first `step` returning `false`.
        pub fn stepped(
            problem: &'a problem::MipProblem,
            rows: &[(row::Id, i128)],
            columns: &[(column::Id, i128)],
            step: &mut dyn FnMut(u64) -> bool,
        ) -> Option<Activities<'a>> {
            let (layout, boxes) = layout::Layout::stepped(problem, rows, columns, step)?;
            let (sums, counts) =
                Activities::sums(problem, (&layout, &boxes), Rule::Production, step)?;

            Some(Activities::assembled(
                problem,
                layout,
                (boxes, sums, counts),
                Rule::Production,
            ))
        }

        /// Builds an activity propagator over `problem` intersected with root `held` [`boxes::Boxes`].
        pub fn within(problem: &'a problem::MipProblem, held: &boxes::Boxes) -> Activities<'a> {
            let (layout, boxes) = layout::Layout::within(problem, held);

            Activities::of(problem, layout, boxes, Rule::Production)
        }

        /// Switches to [`Rule::Thorough`], recomputing row spans and queuing every row while keeping
        /// the current boxes, trail, and touched entry count.
        pub fn thorough(self) -> Activities<'a> {
            let touched = self.touched;
            let problem = self.layout.problem();
            let reread = Activities::of(problem, self.layout, self.boxes, Rule::Thorough);

            Activities {
                touched: touched.saturating_add(reread.touched),
                trail: self.trail,
                ..reread
            }
        }

        /// Returns total matrix entries read so far (including build and caller-charged entries).
        pub fn touched(&self) -> u64 {
            self.touched
        }

        /// Adds caller-scanned `entries` to the touched entry counter.
        pub fn charge(&mut self, entries: u64) {
            self.touched = self.touched.saturating_add(entries);
        }

        /// Returns the current `(lower, upper)` bounds of `column` in `i128`.
        pub fn range(&self, column: column::Id) -> Option<(i128, i128)> {
            self.boxes.get(column.slot()).copied().map(Bounds::wide)
        }

        /// Returns `(upper_slack, lower_slack)` for `row`, or `None` for open sides or wide rows.
        pub fn slack(&self, row: row::Id) -> (Option<i128>, Option<i128>) {
            let (Some((lower, upper)), Some(sum::Exact { least, most, .. })) = (
                self.layout.range(row.slot()),
                self.sums.get(row.slot()).copied().and_then(sum::Sum::exact),
            ) else {
                return (None, None);
            };
            // A side of the activity a free side reaches is unbounded, and leaves no room to read.
            let count = self.count(row.slot());

            (
                (upper < layout::Layout::OPEN && count.least() == 0)
                    .then(|| upper.saturating_sub(least)),
                (lower > -layout::Layout::OPEN && count.most() == 0)
                    .then(|| most.saturating_sub(lower)),
            )
        }

        /// Returns the exact `(min_activity, max_activity)` of `row`, or `None` if wide or unbounded.
        pub fn spread(&self, row: row::Id) -> Option<(i128, i128)> {
            let sum::Exact { least, most, .. } = self
                .sums
                .get(row.slot())
                .copied()
                .and_then(sum::Sum::exact)?;
            if self.count(row.slot()) != engine::Count::ZERO {
                return None;
            }

            Some((least, most))
        }

        /// Returns how many rows are violated when every column sits at its current lower bound.
        pub fn unmet(&self) -> usize {
            self.unmet
        }

        /// Captures a reversible [`Mark`] at the current trail length.
        pub fn mark(&self) -> Mark {
            Mark::new(self.trail.len())
        }

        /// Iterates over `(column, cause_row)` bound changes recorded since `mark` in order.
        pub fn changes(
            &self,
            mark: Mark,
        ) -> impl Iterator<Item = (column::Id, Option<row::Id>)> + '_ {
            let id = |slot: usize| u32::try_from(slot).unwrap_or(u32::MAX);

            self.trail.iter().skip(mark.changes()).map(move |entry| {
                (
                    column::Id::new(id(entry.slot)),
                    entry.cause.map(|row| row::Id::new(id(row))),
                )
            })
        }

        /// Intersects `column`'s box with `(lower, upper)` and updates incident row activities without
        /// propagating.
        pub fn place(&mut self, column: column::Id, (lower, upper): (i128, i128)) -> Verdict {
            self.narrow(column.slot(), (lower, upper), None)
        }

        /// Returns the `(row_slot, coefficient)` incidence list of `column`.
        pub fn column(&self, column: column::Id) -> &[(usize, i64)] {
            self.layout.rows_of(column.slot())
        }

        /// Fixes `column` to `value` and propagates queued rows up to `limit` touched entries.
        pub fn fix(&mut self, column: column::Id, value: i128, limit: u64) -> Verdict {
            match self.narrow(column.slot(), (value, value), None) {
                Verdict::Holds => self.propagate(limit),
                verdict => verdict,
            }
        }

        /// Tightens one `side` of `column` to `value` and propagates queued rows up to `limit`
        /// touched entries.
        pub fn bound(
            &mut self,
            column: column::Id,
            side: bound::Side,
            value: i128,
            limit: u64,
        ) -> Verdict {
            let next = match side {
                bound::Side::Lower => (value, layout::Layout::OPEN),
                bound::Side::Upper => (-layout::Layout::OPEN, value),
            };

            match self.narrow(column.slot(), next, None) {
                Verdict::Holds => self.propagate(limit),
                verdict => verdict,
            }
        }

        /// Drains the row queue in canonical row order until empty, infeasible, or `limit` touched
        /// entries is reached.
        pub fn propagate(&mut self, limit: u64) -> Verdict {
            while let Some(row) = self.queue.pop_first() {
                if self.touched >= limit {
                    self.queue.insert(row);
                    return Verdict::Spent;
                }
                if self.read(row) == Verdict::Empty {
                    return Verdict::Empty;
                }
            }

            Verdict::Holds
        }

        pub(crate) fn count(&self, slot: usize) -> engine::Count {
            self.counts
                .get(slot)
                .copied()
                .unwrap_or(engine::Count::ZERO)
        }
    }

    /// Compact 64-bit column box stored by [`Activities`], using [`Bounds::FREE_LOWER`] and
    /// [`Bounds::FREE_UPPER`] sentinels for unbounded sides.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Bounds {
        lower: i64,
        upper: i64,
    }

    impl Bounds {
        /// Sentinel value representing an unbounded lower side (`-infinity`).
        pub const FREE_LOWER: i64 = i64::MIN;

        /// Sentinel value representing an unbounded upper side (`+infinity`).
        pub const FREE_UPPER: i64 = i64::MAX;

        /// Clamps `(lower, upper)` into 64-bit [`Bounds`].
        pub fn of((lower, upper): (i128, i128)) -> Bounds {
            let narrow = |end: i128| {
                i64::try_from(end).unwrap_or(match end < 0 {
                    true => i64::MIN,
                    false => i64::MAX,
                })
            };

            Bounds {
                lower: narrow(lower),
                upper: narrow(upper),
            }
        }

        /// Widens both endpoints to `i128`.
        pub fn wide(self) -> (i128, i128) {
            (i128::from(self.lower), i128::from(self.upper))
        }

        /// Returns whether an `i128` endpoint equals a free-side sentinel.
        pub fn free(end: i128) -> bool {
            end == i128::from(Bounds::FREE_LOWER) || end == i128::from(Bounds::FREE_UPPER)
        }
    }

    /// Reversible trail mark returned by [`Activities::mark`] and consumed by [`Activities::undo`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Mark(usize);

    impl Mark {
        pub(crate) fn new(changes: usize) -> Mark {
            Mark(changes)
        }

        pub(crate) fn changes(self) -> usize {
            self.0
        }
    }

    /// Two-level bitset priority queue yielding queued row indices in ascending order.
    #[derive(Clone, Debug)]
    pub struct Queue {
        rows: usize,
        words: Vec<u64>,
        summary: Vec<u64>,
        due: usize,
    }

    impl Queue {
        const BITS: usize = 64;

        /// Creates a queue of capacity `rows` initialized with the indices in `due`.
        pub fn of(rows: usize, due: impl IntoIterator<Item = usize>) -> Queue {
            let width = rows.div_ceil(Queue::BITS);
            let empty = Queue {
                rows,
                words: vec![0; width],
                summary: vec![0; width.div_ceil(Queue::BITS)],
                due: 0,
            };

            due.into_iter().fold(empty, |mut queue, row| {
                queue.insert(row);
                queue
            })
        }

        /// Creates a queue of capacity `rows` with every row index `0..rows` queued.
        pub fn every(rows: usize) -> Queue {
            let width = rows.div_ceil(Queue::BITS);

            Queue {
                rows,
                words: Queue::ones(rows),
                summary: Queue::ones(width),
                due: rows,
            }
        }

        /// Queues `row` if it is in range and not already queued.
        pub fn insert(&mut self, row: usize) {
            if row >= self.rows {
                return;
            }
            let (word, bit) = (row / Queue::BITS, row % Queue::BITS);
            let Some(entry) = self.words.get_mut(word) else {
                return;
            };
            if *entry & (1 << bit) != 0 {
                return;
            }
            *entry |= 1 << bit;
            self.due = self.due.saturating_add(1);
            if let Some(block) = self.summary.get_mut(word / Queue::BITS) {
                *block |= 1 << (word % Queue::BITS);
            }
        }

        /// Removes and returns the smallest queued row index, or `None` if empty.
        pub fn pop_first(&mut self) -> Option<usize> {
            if self.due == 0 {
                return None;
            }
            let (at, block) = self
                .summary
                .iter_mut()
                .enumerate()
                .find(|(_, block)| **block != 0)?;
            let word = at
                .saturating_mul(Queue::BITS)
                .saturating_add(usize::try_from(block.trailing_zeros()).unwrap_or(0));
            let entry = self.words.get_mut(word)?;
            let bit = usize::try_from(entry.trailing_zeros()).unwrap_or(0);
            // Each clears its lowest set bit: the row's in its word, and the word's once it is empty.
            *entry &= entry.wrapping_sub(1);
            if *entry == 0 {
                *block &= block.wrapping_sub(1);
            }
            self.due = self.due.saturating_sub(1);

            Some(word.saturating_mul(Queue::BITS).saturating_add(bit))
        }

        /// Returns whether no rows are currently queued.
        pub fn is_empty(&self) -> bool {
            self.due == 0
        }

        /// Removes all queued rows.
        pub fn clear(&mut self) {
            if self.due == 0 {
                return;
            }
            self.words.fill(0);
            self.summary.fill(0);
            self.due = 0;
        }

        fn ones(count: usize) -> Vec<u64> {
            (0..count.div_ceil(Queue::BITS))
                .map(|word| {
                    let left = count.saturating_sub(word.saturating_mul(Queue::BITS));

                    match left >= Queue::BITS {
                        true => u64::MAX,
                        false => (1_u64 << left).wrapping_sub(1),
                    }
                })
                .collect()
        }
    }

    /// Propagation thoroughness rule for [`Activities`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Rule {
        /// Skips re-reading long rows until slack halves and drops small continuous tightenings.
        Production,
        /// Reads every queued row and retains every tightening until a fixed point.
        Thorough,
    }

    /// Outcome of a bound change or propagation step in [`Activities`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Verdict {
        /// All scanned rows remain feasible within the current column boxes.
        Holds,
        /// Some row or column box became infeasible.
        Empty,
        /// The entry budget expired before draining the queue; boxes reached so far remain valid.
        Spent,
    }

    #[cfg(test)]
    mod tests {
        use std::collections::BTreeSet;

        use milp_simplex::{bound, column as engine_column, row as engine_row};

        use crate::lp::propagation::activity;
        use crate::lp::propagation::activity::lists;
        use crate::lp::propagation::activity::sum;
        use crate::model::{column, indicator, problem, row};

        // Two columns, a binary and one on [0, 5] of the kind given, one row over both with the binary's
        // coefficient and the upper side given, and a record from the binary to the other naming it.
        fn recorded(kind: column::Integrality, scale: i64, upper: i64) -> problem::MipProblem {
            let boxed = |upper, kind| {
                column::Column::new(engine_column::Bounds::new(0, upper).unwrap(), kind)
            };
            let (literal, forced) = (column::Id::new(0), column::Id::new(1));

            problem::MipProblem::new(
                column::Columns::new(vec![boxed(1, column::Integrality::Integer), boxed(5, kind)]),
                row::Rows::new(vec![row::Row::new(
                    vec![(forced, 1), (literal, scale)],
                    engine_row::Range::AtMost(upper),
                    row::Origin::Model(row::Tag::new(0)),
                )]),
                indicator::Indicators::new(vec![indicator::Indicator::new(
                    literal,
                    forced,
                    row::Id::new(0),
                )]),
                Default::default(),
                Default::default(),
                Default::default(),
                Default::default(),
            )
        }

        // A row's spread is its least and most activity over the boxes as they stand, and its slack's
        // upper room is its upper side less the least; both follow a fix and come back on undo.
        #[test]
        fn a_rows_spread_follows_the_boxes_and_its_slack() {
            let (literal, row) = (column::Id::new(0), row::Id::new(0));
            let problem = recorded(column::Integrality::Integer, -2, 6);
            let mut activities = activity::Activities::new(&problem, &[], &[]);
            assert_eq!(activities.spread(row), Some((-2, 5)));
            assert_eq!(activities.slack(row), (Some(8), None));
            let mark = activities.mark();
            assert_eq!(
                activities.fix(literal, 1, u64::MAX),
                activity::Verdict::Holds
            );
            assert_eq!(activities.spread(row), Some((-2, 3)));
            assert_eq!(activities.slack(row), (Some(8), None));
            activities.undo(mark);
            assert_eq!(activities.spread(row), Some((-2, 5)));
        }

        // Placing a column narrows its box and moves its rows' spreads with it but reads no row, so the
        // other column keeps the box a fix would narrow; the column's rows are listed with their
        // coefficients, and undo takes the placement back.
        #[test]
        fn a_placed_column_moves_its_rows_spreads_and_narrows_no_other_box() {
            let (literal, forced, row) = (column::Id::new(0), column::Id::new(1), row::Id::new(0));
            let problem = recorded(column::Integrality::Integer, 5, 5);
            let mut activities = activity::Activities::new(&problem, &[], &[]);
            assert_eq!(activities.column(literal), &[(0, 5)]);
            assert_eq!(activities.column(forced), &[(0, 1)]);
            let mark = activities.mark();
            assert_eq!(activities.place(literal, (1, 1)), activity::Verdict::Holds);
            assert_eq!(activities.range(literal), Some((1, 1)));
            assert_eq!(activities.range(forced), Some((0, 5)));
            assert_eq!(activities.spread(row), Some((5, 10)));
            assert_eq!(activities.place(literal, (0, 0)), activity::Verdict::Empty);
            activities.undo(mark);
            assert_eq!(activities.range(literal), Some((0, 1)));
            assert_eq!(activities.spread(row), Some((0, 10)));
            assert_eq!(
                activities.fix(literal, 1, u64::MAX),
                activity::Verdict::Holds
            );
            assert_eq!(activities.range(forced), Some((0, 0)));
        }

        // A box narrows by a row or not at all. A record whose row leaves room for the literal at one
        // beside its column above zero narrows nothing either way, though the record's rule would; a
        // record whose row states the rule gives the rule's bounds both ways, read off the row.
        #[test]
        fn a_record_narrows_nothing_its_row_does_not() {
            let (literal, forced) = (column::Id::new(0), column::Id::new(1));
            for kind in [
                column::Integrality::Integer,
                column::Integrality::Continuous,
            ] {
                let loose = recorded(kind, 1, 6);
                let mut opened = activity::Activities::new(&loose, &[], &[]);
                assert_eq!(opened.fix(literal, 1, u64::MAX), activity::Verdict::Holds);
                assert_eq!(opened.range(forced), Some((0, 5)));
                let mut raised = activity::Activities::new(&loose, &[], &[]);
                assert_eq!(
                    raised.bound(forced, bound::Side::Lower, 1, u64::MAX),
                    activity::Verdict::Holds
                );
                assert_eq!(raised.range(literal), Some((0, 1)));

                let stated = recorded(kind, 5, 5);
                let mut opened = activity::Activities::new(&stated, &[], &[]);
                assert_eq!(opened.fix(literal, 1, u64::MAX), activity::Verdict::Holds);
                assert_eq!(opened.range(forced), Some((0, 0)));
                let mut raised = activity::Activities::new(&stated, &[], &[]);
                assert_eq!(
                    raised.bound(forced, bound::Side::Lower, 1, u64::MAX),
                    activity::Verdict::Holds
                );
                assert_eq!(raised.range(literal), Some((0, 0)));
            }
        }

        #[test]
        fn a_term_whose_box_fits_the_slack_on_each_side_read_keeps_its_box() {
            let kinds = [
                column::Integrality::Integer,
                column::Integrality::Continuous,
            ];
            let mut kept = 0_usize;
            for a in (-4_i64..=4).filter(|a| *a != 0) {
                for l in -3_i128..=2 {
                    for u in l..=l + 3 {
                        for kind in kinds {
                            let wide = i128::from(a);
                            let (low, high) = match a > 0 {
                                true => (wide * l, wide * u),
                                false => (wide * u, wide * l),
                            };
                            for rest in -4_i128..=4 {
                                for spread in 0_i128..=4 {
                                    let (least, most) = (rest + low, rest + spread + high);
                                    for up in (0_i128..=10).map(Some).chain([None]) {
                                        for down in (0_i128..=10).map(Some).chain([None]) {
                                            let upper = up.map(|slack| least + slack);
                                            let lower = down.map(|slack| most - slack);
                                            let term = sum::Term::new(a, (l, u), kind);
                                            if term.fits(down, up) {
                                                kept += 1;
                                                assert_eq!(
                                                    term.narrowed(lower, upper, (least, most)),
                                                    (l, u),
                                                    "a {a} box {l}..{u} {kind:?} least {least} most {most} sides {lower:?} {upper:?}"
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert!(kept > 0);
        }

        #[test]
        fn the_queue_takes_the_least_due_row_first_and_each_once() {
            for rows in [1_usize, 63, 64, 65, 130, 4_097] {
                let mut queue = activity::Queue::every(rows);
                let mut model: BTreeSet<usize> = (0..rows).collect();
                // A fixed walk of takes, inserts (some past the rows) and clears.
                let mut state = 0x9e37_79b9_u64;
                for step in 0..20_000_usize {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    let pick = usize::try_from(state >> 33).unwrap() % (rows + 2);
                    match step % 7 {
                        0..=2 => assert_eq!(queue.pop_first(), model.pop_first()),
                        3..=5 => {
                            queue.insert(pick);
                            if pick < rows {
                                model.insert(pick);
                            }
                        }
                        _ if step % 700 == 6 => {
                            queue.clear();
                            model.clear();
                        }
                        _ => {}
                    }
                }
                while let Some(row) = model.pop_first() {
                    assert_eq!(queue.pop_first(), Some(row));
                }
                assert_eq!(queue.pop_first(), None);
            }
        }

        #[test]
        fn the_lists_keep_each_slots_items_in_the_order_given() {
            let pairs: Vec<(usize, (usize, i64))> = (0..500_usize)
                .map(|at| {
                    (
                        (at * 7 + at / 3) % 23,
                        (at, i64::try_from(at).unwrap() - 250),
                    )
                })
                .collect();
            let width = 20;
            let lists = lists::Lists::of(width, || pairs.iter().copied());
            let expected: Vec<Vec<(usize, i64)>> = (0..width)
                .map(|slot| {
                    pairs
                        .iter()
                        .filter(|(at, _)| *at == slot)
                        .map(|(_, item)| *item)
                        .collect()
                })
                .collect();
            assert_eq!(lists.width(), width);
            for (slot, listed) in expected.iter().enumerate() {
                assert_eq!(lists.get(slot), listed.as_slice());
            }
            assert!(lists.get(width).is_empty());
            assert_eq!(lists.len(), expected.iter().map(Vec::len).sum::<usize>());
        }

        // The lists given group by group, a step after each, are the lists of the groups' pairs in
        // turn, and a step that answers false ends the build there.
        #[test]
        fn the_stepped_lists_are_the_lists_of_their_groups_in_turn() {
            let pairs: Vec<(usize, (usize, i64))> = (0..300_usize)
                .map(|at| ((at * 11 + at / 5) % 17, (at, i64::try_from(at).unwrap())))
                .collect();
            let group = |at: usize| pairs.iter().copied().skip(at * 7).take(7);
            let groups = pairs.len().div_ceil(7);
            let mut placed = Vec::new();
            let stepped = lists::Lists::stepped(16, groups, group, &mut |items| {
                placed.push(items);
                true
            })
            .unwrap();
            assert_eq!(stepped, lists::Lists::of(16, || pairs.iter().copied()));
            assert_eq!(placed.len(), groups);
            assert_eq!(placed.iter().sum::<u64>(), 300);
            let mut steps = 0;
            let stopped = lists::Lists::stepped(16, groups, group, &mut |_| {
                steps += 1;
                steps < 3
            });
            assert_eq!((stopped, steps), (None, 3));
        }

        // The activities built row by row are those built whole, their steps reading the build's whole
        // count of entries, over boxes with finite sides and with a free one; a step that answers false
        // ends the build with what it stepped.
        #[test]
        fn the_stepped_build_is_the_whole_build_and_steps_its_reading() {
            let integer = column::Integrality::Integer;
            let boxed = |lower, upper| {
                column::Column::new(engine_column::Bounds::new(lower, upper).unwrap(), integer)
            };
            let free = column::Column::sided(column::Side::Free, column::Side::Finite(4), integer)
                .unwrap();
            let ids = [0, 1, 2].map(column::Id::new);
            let rows = || {
                row::Rows::new(vec![
                    row::Row::new(
                        vec![(ids[0], 2), (ids[1], 3)],
                        engine_row::Range::AtMost(7),
                        row::Origin::Model(row::Tag::new(0)),
                    ),
                    row::Row::new(
                        vec![(ids[0], 1), (ids[1], -1), (ids[2], 4)],
                        engine_row::Range::AtLeast(1),
                        row::Origin::Model(row::Tag::new(0)),
                    ),
                    row::Row::new(
                        vec![(ids[2], 1)],
                        engine_row::Range::Equal(2),
                        row::Origin::Model(row::Tag::new(0)),
                    ),
                ])
            };
            for (third, third_boxed) in [(boxed(0, 6), true), (free, false)] {
                let problem = problem::MipProblem::new(
                    column::Columns::new(vec![boxed(0, 3), boxed(-2, 5), third]),
                    rows(),
                    Default::default(),
                    Default::default(),
                    Default::default(),
                    Default::default(),
                    Default::default(),
                );
                assert_eq!(problem.boxed(), third_boxed);
                let caps = ([(row::Id::new(0), 6_i128)], [(ids[1], 4_i128)]);
                let whole = activity::Activities::new(&problem, &caps.0, &caps.1);
                let mut read = 0;
                let stepped =
                    activity::Activities::stepped(&problem, &caps.0, &caps.1, &mut |entries| {
                        read += entries;
                        true
                    })
                    .unwrap();
                assert_eq!(format!("{stepped:?}"), format!("{whole:?}"));
                assert_eq!(read, whole.touched());
                let mut steps = 0;
                let stopped =
                    activity::Activities::stepped(&problem, &caps.0, &caps.1, &mut |_| {
                        steps += 1;
                        steps < 4
                    });
                assert!(stopped.is_none());
                assert_eq!(steps, 4);
            }
        }
    }
}

pub(crate) mod boxed {
    //! Activity-based bound propagation over finite column boxes.
    //!
    //! # References
    //!
    //! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.

    use std::borrow::Cow;

    use milp_simplex::{bound, engine};

    use super::queue;
    use crate::lp::{column, domain, propagation, row};
    use crate::model::column as core_column;

    // Boxed propagator runner over finite-sided column domains.
    pub(crate) struct Boxed<'a> {
        propagator: &'a propagation::Propagator<'a>,
    }

    impl<'a> Boxed<'a> {
        pub(crate) fn new(propagator: &'a propagation::Propagator<'a>) -> Boxed<'a> {
            Boxed { propagator }
        }

        pub(crate) fn run_changed(
            &self,
            engine: &engine::Engine,
            start: &domain::Domain,
            changed: Option<&[column::Id]>,
        ) -> propagation::Propagated {
            let formulation = self.propagator.formulation();
            let (mut sweep, mut queue) = match changed {
                None => {
                    if formulation.row_count() == 0 && formulation.held_count() == 0 {
                        return propagation::Propagator::unchanged(start);
                    }
                    (queue::Sweep::Full, queue::DirtyQueue::empty())
                }
                Some([]) => return propagation::Propagator::unchanged(start),
                Some(columns) => {
                    let dirty = queue::DirtyQueue::from_columns(formulation, columns);
                    if dirty.is_current_empty() {
                        return propagation::Propagator::unchanged(start);
                    }
                    (queue::Sweep::Dirty, dirty)
                }
            };

            let mut state = BoxedState::new(self.propagator, start);
            let mut completion = propagation::Completion::Complete;

            'passes: for (pass, _) in (0_u32..).zip(0..propagation::Propagator::PASSES) {
                let outcome = match sweep {
                    queue::Sweep::Full => self.scan_all(engine, &mut state, &mut queue, pass),
                    queue::Sweep::Dirty => self.scan_dirty(engine, &mut state, &mut queue, pass),
                };
                match outcome {
                    queue::RowOutcome::Continue => {}
                    queue::RowOutcome::Truncated => {
                        completion = propagation::Completion::Truncated;
                        break 'passes;
                    }
                    queue::RowOutcome::Empty(source) => {
                        return propagation::Propagated::Empty {
                            touched: state.touched,
                            log: state.log,
                            source,
                        };
                    }
                }

                if queue.is_next_empty() {
                    break;
                }
                if pass as usize + 1 == propagation::Propagator::PASSES {
                    completion = propagation::Completion::Truncated;
                    break;
                }
                sweep = queue::Sweep::Dirty;
                queue.advance_pass();
            }

            propagation::Propagator::finish(
                start,
                formulation.map(),
                state.boxes,
                state.log,
                state.touched,
                completion,
            )
        }

        fn scan_all(
            &self,
            engine: &engine::Engine,
            state: &mut BoxedState<'_>,
            queue: &mut queue::DirtyQueue,
            pass: u32,
        ) -> queue::RowOutcome {
            let formulation = self.propagator.formulation();
            let level = self.propagator.level();
            // Active engine rows in engine order, then held rows in canonical row order.
            for (row_index, listed) in formulation.rows().iter().enumerate() {
                if !formulation.is_active(listed, level) {
                    continue;
                }
                let outcome = state.scan_line(
                    propagation::Line::Row(listed.id()),
                    listed.terms(),
                    Boxed::row_range(engine, listed),
                    pass,
                );
                if !matches!(outcome, queue::RowOutcome::Continue) {
                    return outcome;
                }
                if !state.row_changed.is_empty() {
                    queue.notify_from_row(
                        formulation,
                        row_index,
                        &state.row_changed,
                        queue::Sweep::Full,
                    );
                    state.row_changed.clear();
                }
            }
            for (held_index, listed) in formulation.held().iter().enumerate() {
                let interval = listed.interval();
                let outcome = state.scan_line(
                    propagation::Line::Held(listed.row()),
                    listed.terms(),
                    (i128::from(interval.lower()), i128::from(interval.upper())),
                    pass,
                );
                if !matches!(outcome, queue::RowOutcome::Continue) {
                    return outcome;
                }
                if !state.row_changed.is_empty() {
                    queue.notify_from_held(
                        formulation,
                        held_index,
                        &state.row_changed,
                        queue::Sweep::Full,
                    );
                    state.row_changed.clear();
                }
            }

            queue::RowOutcome::Continue
        }

        fn scan_dirty(
            &self,
            engine: &engine::Engine,
            state: &mut BoxedState<'_>,
            queue: &mut queue::DirtyQueue,
            pass: u32,
        ) -> queue::RowOutcome {
            let formulation = self.propagator.formulation();
            let level = self.propagator.level();
            let all_rows = formulation.rows();
            while let Some(row_index) = queue.pop_row() {
                let Some(listed) = all_rows.get(row_index) else {
                    continue;
                };
                if !formulation.is_active(listed, level) {
                    continue;
                }
                let outcome = state.scan_line(
                    propagation::Line::Row(listed.id()),
                    listed.terms(),
                    Boxed::row_range(engine, listed),
                    pass,
                );
                if !matches!(outcome, queue::RowOutcome::Continue) {
                    return outcome;
                }
                if !state.row_changed.is_empty() {
                    queue.notify_from_row(
                        formulation,
                        row_index,
                        &state.row_changed,
                        queue::Sweep::Dirty,
                    );
                    state.row_changed.clear();
                }
            }
            let all_held = formulation.held();
            while let Some(held_index) = queue.pop_held() {
                let Some(listed) = all_held.get(held_index) else {
                    continue;
                };
                let interval = listed.interval();
                let outcome = state.scan_line(
                    propagation::Line::Held(listed.row()),
                    listed.terms(),
                    (i128::from(interval.lower()), i128::from(interval.upper())),
                    pass,
                );
                if !matches!(outcome, queue::RowOutcome::Continue) {
                    return outcome;
                }
                if !state.row_changed.is_empty() {
                    queue.notify_from_held(
                        formulation,
                        held_index,
                        &state.row_changed,
                        queue::Sweep::Dirty,
                    );
                    state.row_changed.clear();
                }
            }

            queue::RowOutcome::Continue
        }

        fn row_range(engine: &engine::Engine, listed: &row::Row) -> (i128, i128) {
            engine
                .bounds(bound::Target::Row(listed.id()))
                .map_or((i128::MIN / 4, i128::MAX / 4), |bounds| {
                    (i128::from(bounds.lower()), i128::from(bounds.upper()))
                })
        }
    }

    struct BoxedState<'a> {
        propagator: &'a propagation::Propagator<'a>,
        boxes: Cow<'a, [domain::Interval]>,
        touched: u64,
        log: Vec<propagation::Derived>,
        row_changed: Vec<column::Id>,
    }

    impl<'a> BoxedState<'a> {
        fn new(
            propagator: &'a propagation::Propagator<'a>,
            start: &'a domain::Domain,
        ) -> BoxedState<'a> {
            BoxedState {
                propagator,
                boxes: Cow::Borrowed(start.boxes()),
                touched: 0,
                log: Vec::new(),
                row_changed: Vec::new(),
            }
        }

        fn scan_line(
            &mut self,
            line: propagation::Line,
            terms: &[(column::Id, i64)],
            (lower, upper): (i128, i128),
            pass: u32,
        ) -> queue::RowOutcome {
            if self.propagator.weights().propagation(self.touched)
                >= self.propagator.grain().units()
            {
                return queue::RowOutcome::Truncated;
            }
            self.touched = self.touched.saturating_add(terms.len() as u64);
            let (least, most) = terms
                .iter()
                .fold((0_i128, 0_i128), |(least, most), (id, a)| {
                    let (l, u) = self
                        .boxes
                        .get(id.slot())
                        .map_or((0_i128, 0_i128), |interval| {
                            (i128::from(interval.lower()), i128::from(interval.upper()))
                        });
                    let a = i128::from(*a);
                    match a > 0 {
                        true => (least + a * l, most + a * u),
                        false => (least + a * u, most + a * l),
                    }
                });
            if least > upper || most < lower {
                return queue::RowOutcome::Empty(propagation::Emptied::Line { line, pass });
            }

            let map = self.propagator.formulation().map();
            let reading = self.log.len();
            for (id, a) in terms.iter() {
                let Some(interval) = self.boxes.get(id.slot()).copied() else {
                    continue;
                };
                let (l, u) = (i128::from(interval.lower()), i128::from(interval.upper()));
                let a = i128::from(*a);
                let (rest_least, rest_most) = match a > 0 {
                    true => (least - a * l, most - a * u),
                    false => (least - a * u, most - a * l),
                };
                let kind = map
                    .integrality(*id)
                    .unwrap_or(core_column::Integrality::Continuous);
                let (from, to) = match a > 0 {
                    true => (
                        propagation::Rounding::up(lower - rest_most, a, kind),
                        propagation::Rounding::down(upper - rest_least, a, kind),
                    ),
                    false => (
                        propagation::Rounding::up(upper - rest_least, a, kind),
                        propagation::Rounding::down(lower - rest_most, a, kind),
                    ),
                };
                let next = (l.max(from), u.min(to));
                if next.0 > next.1 {
                    return queue::RowOutcome::Empty(propagation::Emptied::Column {
                        column: *id,
                        line,
                        pass,
                    });
                }
                if next != (l, u) {
                    let updated = domain::Interval::new(
                        i64::try_from(next.0).unwrap_or(interval.lower()),
                        i64::try_from(next.1).unwrap_or(interval.upper()),
                    );
                    if let Some(slot) = self.boxes.to_mut().get_mut(id.slot()) {
                        *slot = updated;
                    }
                    self.log
                        .extend(propagation::Propagator::derived((l, u), next).map(
                            |(side, value, previous)| {
                                propagation::Derived::new(
                                    *id, side, value, previous, line, pass, reading,
                                )
                            },
                        ));
                    self.row_changed.push(*id);
                }
            }

            queue::RowOutcome::Continue
        }
    }
}
pub(crate) mod queue {
    //! Canonical-order dirty-row queue for incremental bound propagation, because waking rows strictly after the current row preserves exact full-sweep ordering.

    use std::collections::BTreeSet;

    use crate::lp::{column, formulation, propagation};

    // Whether the current propagation pass sweeps every active/held row or only queued dirty rows.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Sweep {
        Full,
        Dirty,
    }

    pub(crate) enum RowOutcome {
        Continue,
        Truncated,
        Empty(propagation::Emptied),
    }

    pub(crate) struct DirtyQueue {
        rows: BTreeSet<usize>,
        held: BTreeSet<usize>,
        next_rows: BTreeSet<usize>,
        next_held: BTreeSet<usize>,
    }

    impl DirtyQueue {
        pub(crate) fn empty() -> DirtyQueue {
            DirtyQueue {
                rows: BTreeSet::new(),
                held: BTreeSet::new(),
                next_rows: BTreeSet::new(),
                next_held: BTreeSet::new(),
            }
        }

        pub(crate) fn from_columns(
            formulation: &formulation::Formulation,
            columns: &[column::Id],
        ) -> DirtyQueue {
            let mut queue = DirtyQueue::empty();
            for &column in columns {
                queue.rows.extend(formulation.incident_rows(column));
                queue.held.extend(formulation.incident_held(column));
            }

            queue
        }

        pub(crate) fn is_current_empty(&self) -> bool {
            self.rows.is_empty() && self.held.is_empty()
        }

        pub(crate) fn is_next_empty(&self) -> bool {
            self.next_rows.is_empty() && self.next_held.is_empty()
        }

        pub(crate) fn pop_row(&mut self) -> Option<usize> {
            self.rows.pop_first()
        }

        pub(crate) fn pop_held(&mut self) -> Option<usize> {
            self.held.pop_first()
        }

        // Wake downstream rows strictly after `row_index` in the same pass during a dirty sweep
        // (preserving canonical ascending row order identical to a full sweep) and queue earlier/self
        // rows for the next pass.
        pub(crate) fn notify_from_row(
            &mut self,
            formulation: &formulation::Formulation,
            row_index: usize,
            columns: &[column::Id],
            sweep: Sweep,
        ) {
            for &column in columns {
                match sweep {
                    Sweep::Full => {
                        for &incident in formulation.incident_rows(column) {
                            if incident > row_index {
                                break;
                            }
                            self.next_rows.insert(incident);
                        }
                    }
                    Sweep::Dirty => {
                        for &incident in formulation.incident_rows(column) {
                            if incident > row_index {
                                self.rows.insert(incident);
                            } else {
                                self.next_rows.insert(incident);
                            }
                        }
                        self.held.extend(formulation.incident_held(column));
                    }
                }
            }
        }

        pub(crate) fn notify_from_held(
            &mut self,
            formulation: &formulation::Formulation,
            held_index: usize,
            columns: &[column::Id],
            sweep: Sweep,
        ) {
            for &column in columns {
                self.next_rows.extend(formulation.incident_rows(column));
                match sweep {
                    Sweep::Full => {
                        for &incident in formulation.incident_held(column) {
                            if incident > held_index {
                                break;
                            }
                            self.next_held.insert(incident);
                        }
                    }
                    Sweep::Dirty => {
                        for &incident in formulation.incident_held(column) {
                            if incident > held_index {
                                self.held.insert(incident);
                            } else {
                                self.next_held.insert(incident);
                            }
                        }
                    }
                }
            }
        }

        pub(crate) fn advance_pass(&mut self) {
            self.rows = std::mem::take(&mut self.next_rows);
            self.held = std::mem::take(&mut self.next_held);
        }
    }
}
pub(crate) mod sided {
    //! Activity-based bound propagation with infinite contributions counted.
    //!
    //! # References
    //!
    //! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use std::borrow::Cow;

    use milp_simplex::{bound, column as engine_column, engine};

    use super::queue;
    use crate::lp::{column, domain, propagation, row};
    use crate::model::column as core_column;

    // The propagator's run over boxes some of whose sides only steer: such a side is no bound, so
    // each row counts the terms that take a side of its activity from one, reads that side only
    // while at most one term does, and then narrows only that term from it.
    pub(crate) struct Sided<'a> {
        propagator: &'a propagation::Propagator<'a>,
    }

    impl<'a> Sided<'a> {
        pub(crate) fn new(propagator: &'a propagation::Propagator<'a>) -> Sided<'a> {
            Sided { propagator }
        }

        pub(crate) fn run_changed(
            &self,
            engine: &engine::Engine,
            start: &domain::Domain,
            free: &[engine_column::Steering],
            changed: Option<&[column::Id]>,
        ) -> propagation::Propagated {
            let formulation = self.propagator.formulation();
            let (mut sweep, mut queue) = match changed {
                None => {
                    if formulation.row_count() == 0 && formulation.held_count() == 0 {
                        return propagation::Propagator::unchanged(start);
                    }
                    (queue::Sweep::Full, queue::DirtyQueue::empty())
                }
                Some([]) => return propagation::Propagator::unchanged(start),
                Some(columns) => {
                    let dirty = queue::DirtyQueue::from_columns(formulation, columns);
                    if dirty.is_current_empty() {
                        return propagation::Propagator::unchanged(start);
                    }
                    (queue::Sweep::Dirty, dirty)
                }
            };

            let mut state = SidedState::new(self.propagator, start, free);
            let mut completion = propagation::Completion::Complete;

            'passes: for (pass, _) in (0_u32..).zip(0..propagation::Propagator::PASSES) {
                let outcome = match sweep {
                    queue::Sweep::Full => self.scan_all(engine, &mut state, &mut queue, pass),
                    queue::Sweep::Dirty => self.scan_dirty(engine, &mut state, &mut queue, pass),
                };
                match outcome {
                    queue::RowOutcome::Continue => {}
                    queue::RowOutcome::Truncated => {
                        completion = propagation::Completion::Truncated;
                        break 'passes;
                    }
                    queue::RowOutcome::Empty(source) => {
                        return propagation::Propagated::Empty {
                            touched: state.touched,
                            log: state.log,
                            source,
                        };
                    }
                }

                if queue.is_next_empty() {
                    break;
                }
                if pass as usize + 1 == propagation::Propagator::PASSES {
                    completion = propagation::Completion::Truncated;
                    break;
                }
                sweep = queue::Sweep::Dirty;
                queue.advance_pass();
            }

            propagation::Propagator::finish(
                start,
                formulation.map(),
                state.boxes,
                state.log,
                state.touched,
                completion,
            )
        }

        fn scan_all(
            &self,
            engine: &engine::Engine,
            state: &mut SidedState<'_>,
            queue: &mut queue::DirtyQueue,
            pass: u32,
        ) -> queue::RowOutcome {
            let formulation = self.propagator.formulation();
            let level = self.propagator.level();
            for (row_index, listed) in formulation.rows().iter().enumerate() {
                if !formulation.is_active(listed, level) {
                    continue;
                }
                let outcome = state.scan_line(
                    propagation::Line::Row(listed.id()),
                    listed.terms(),
                    self.row_range(engine, listed),
                    pass,
                );
                if !matches!(outcome, queue::RowOutcome::Continue) {
                    return outcome;
                }
                if !state.row_changed.is_empty() {
                    queue.notify_from_row(
                        formulation,
                        row_index,
                        &state.row_changed,
                        queue::Sweep::Full,
                    );
                    state.row_changed.clear();
                }
            }
            for (held_index, listed) in formulation.held().iter().enumerate() {
                let interval = listed.interval();
                let outcome = state.scan_line(
                    propagation::Line::Held(listed.row()),
                    listed.terms(),
                    (i128::from(interval.lower()), i128::from(interval.upper())),
                    pass,
                );
                if !matches!(outcome, queue::RowOutcome::Continue) {
                    return outcome;
                }
                if !state.row_changed.is_empty() {
                    queue.notify_from_held(
                        formulation,
                        held_index,
                        &state.row_changed,
                        queue::Sweep::Full,
                    );
                    state.row_changed.clear();
                }
            }

            queue::RowOutcome::Continue
        }

        fn scan_dirty(
            &self,
            engine: &engine::Engine,
            state: &mut SidedState<'_>,
            queue: &mut queue::DirtyQueue,
            pass: u32,
        ) -> queue::RowOutcome {
            let formulation = self.propagator.formulation();
            let level = self.propagator.level();
            let all_rows = formulation.rows();
            while let Some(row_index) = queue.pop_row() {
                let Some(listed) = all_rows.get(row_index) else {
                    continue;
                };
                if !formulation.is_active(listed, level) {
                    continue;
                }
                let outcome = state.scan_line(
                    propagation::Line::Row(listed.id()),
                    listed.terms(),
                    self.row_range(engine, listed),
                    pass,
                );
                if !matches!(outcome, queue::RowOutcome::Continue) {
                    return outcome;
                }
                if !state.row_changed.is_empty() {
                    queue.notify_from_row(
                        formulation,
                        row_index,
                        &state.row_changed,
                        queue::Sweep::Dirty,
                    );
                    state.row_changed.clear();
                }
            }
            let all_held = formulation.held();
            while let Some(held_index) = queue.pop_held() {
                let Some(listed) = all_held.get(held_index) else {
                    continue;
                };
                let interval = listed.interval();
                let outcome = state.scan_line(
                    propagation::Line::Held(listed.row()),
                    listed.terms(),
                    (i128::from(interval.lower()), i128::from(interval.upper())),
                    pass,
                );
                if !matches!(outcome, queue::RowOutcome::Continue) {
                    return outcome;
                }
                if !state.row_changed.is_empty() {
                    queue.notify_from_held(
                        formulation,
                        held_index,
                        &state.row_changed,
                        queue::Sweep::Dirty,
                    );
                    state.row_changed.clear();
                }
            }

            queue::RowOutcome::Continue
        }

        fn row_range(&self, engine: &engine::Engine, listed: &row::Row) -> (i128, i128) {
            let open = i128::MAX / 4;
            let formulation = self.propagator.formulation();

            engine
                .bounds(bound::Target::Row(listed.id()))
                .map_or((-open, open), |bounds| {
                    let held = domain::Interval::new(bounds.lower(), bounds.upper());
                    let steers = formulation.open(listed.terms(), listed.range(), held);

                    (
                        match steers.lower {
                            true => -open,
                            false => i128::from(bounds.lower()),
                        },
                        match steers.upper {
                            true => open,
                            false => i128::from(bounds.upper()),
                        },
                    )
                })
        }

        fn parts(
            boxes: &[domain::Interval],
            steers: &[engine_column::Steering],
            id: column::Id,
            a: i64,
        ) -> (Option<i128>, Option<i128>) {
            let (l, u) = boxes.get(id.slot()).map_or((0_i128, 0_i128), |interval| {
                (i128::from(interval.lower()), i128::from(interval.upper()))
            });
            let free = steers
                .get(id.slot())
                .copied()
                .unwrap_or(engine_column::Steering::NONE);
            let a = i128::from(a);
            let at_lower = (!free.lower).then_some(a * l);
            let at_upper = (!free.upper).then_some(a * u);

            match a > 0 {
                true => (at_lower, at_upper),
                false => (at_upper, at_lower),
            }
        }
    }

    struct SidedState<'a> {
        propagator: &'a propagation::Propagator<'a>,
        boxes: Cow<'a, [domain::Interval]>,
        steers: Cow<'a, [engine_column::Steering]>,
        touched: u64,
        log: Vec<propagation::Derived>,
        row_changed: Vec<column::Id>,
    }

    impl<'a> SidedState<'a> {
        fn new(
            propagator: &'a propagation::Propagator<'a>,
            start: &'a domain::Domain,
            free: &'a [engine_column::Steering],
        ) -> SidedState<'a> {
            SidedState {
                propagator,
                boxes: Cow::Borrowed(start.boxes()),
                steers: Cow::Borrowed(free),
                touched: 0,
                log: Vec::new(),
                row_changed: Vec::new(),
            }
        }

        fn scan_line(
            &mut self,
            line: propagation::Line,
            terms: &[(column::Id, i64)],
            (lower, upper): (i128, i128),
            pass: u32,
        ) -> queue::RowOutcome {
            if self.propagator.weights().propagation(self.touched)
                >= self.propagator.grain().units()
            {
                return queue::RowOutcome::Truncated;
            }
            self.touched = self.touched.saturating_add(terms.len() as u64);
            let (least, most, free_least, free_most) = terms.iter().fold(
                (0_i128, 0_i128, 0_u32, 0_u32),
                |(least, most, free_least, free_most), (id, a)| {
                    let (low, high) = Sided::parts(&self.boxes, &self.steers, *id, *a);

                    (
                        least + low.unwrap_or(0),
                        most + high.unwrap_or(0),
                        free_least + u32::from(low.is_none()),
                        free_most + u32::from(high.is_none()),
                    )
                },
            );
            if (free_least == 0 && least > upper) || (free_most == 0 && most < lower) {
                return queue::RowOutcome::Empty(propagation::Emptied::Line { line, pass });
            }

            let map = self.propagator.formulation().map();
            let limit = i128::from(engine_column::Bounds::LIMIT);
            let reading = self.log.len();
            for (id, a) in terms.iter() {
                let Some(interval) = self.boxes.get(id.slot()).copied() else {
                    continue;
                };
                let (l, u) = (i128::from(interval.lower()), i128::from(interval.upper()));
                let (low, high) = Sided::parts(&self.boxes, &self.steers, *id, *a);
                let rest = |count: u32, part: Option<i128>, sum: i128| match (count, part) {
                    (0, Some(part)) => Some(sum - part),
                    (1, None) => Some(sum),
                    _ => None,
                };
                let (rest_least, rest_most) =
                    (rest(free_least, low, least), rest(free_most, high, most));
                let a = i128::from(*a);
                let kind = map
                    .integrality(*id)
                    .unwrap_or(core_column::Integrality::Continuous);
                let from_upper = rest_least.map(|rest| upper - rest);
                let from_lower = rest_most.map(|rest| lower - rest);
                let (from, to) = match a > 0 {
                    true => (
                        from_lower.map(|bound| propagation::Rounding::up(bound, a, kind)),
                        from_upper.map(|bound| propagation::Rounding::down(bound, a, kind)),
                    ),
                    false => (
                        from_upper.map(|bound| propagation::Rounding::up(bound, a, kind)),
                        from_lower.map(|bound| propagation::Rounding::down(bound, a, kind)),
                    ),
                };
                let free = self
                    .steers
                    .get(id.slot())
                    .copied()
                    .unwrap_or(engine_column::Steering::NONE);
                // A free side takes a value only where it is tighter and within the limit.
                let take = |value: Option<i128>, free: bool| {
                    value.filter(|value| !free || value.abs() <= limit)
                };
                let mut next = (
                    take(from, free.lower).map_or(l, |from| l.max(from)),
                    take(to, free.upper).map_or(u, |to| u.min(to)),
                );
                // A value past a free side's steering value crosses nothing: it is not taken.
                if next.0 > next.1 && free.lower && next.0 == l {
                    next.1 = u;
                }
                if next.0 > next.1 && free.upper && next.1 == u {
                    next.0 = l;
                }
                if next.0 > next.1 {
                    return queue::RowOutcome::Empty(propagation::Emptied::Column {
                        column: *id,
                        line,
                        pass,
                    });
                }
                if next != (l, u) {
                    let updated = domain::Interval::new(
                        i64::try_from(next.0).unwrap_or(interval.lower()),
                        i64::try_from(next.1).unwrap_or(interval.upper()),
                    );
                    if let Some(slot) = self.boxes.to_mut().get_mut(id.slot()) {
                        *slot = updated;
                    }
                    let steers = self.steers.to_mut();
                    if steers.len() <= id.slot() {
                        steers.resize(self.boxes.len(), engine_column::Steering::NONE);
                    }
                    if let Some(slot) = steers.get_mut(id.slot()) {
                        *slot = engine_column::Steering {
                            lower: slot.lower && next.0 == l,
                            upper: slot.upper && next.1 == u,
                        };
                    }
                    self.log
                        .extend(propagation::Propagator::derived((l, u), next).map(
                            |(side, value, previous)| {
                                propagation::Derived::new(
                                    *id, side, value, previous, line, pass, reading,
                                )
                            },
                        ));
                    self.row_changed.push(*id);
                }
            }

            queue::RowOutcome::Continue
        }
    }
}

use std::borrow::Cow;

use milp_simplex::{bound, column as engine_column, engine, row as engine_row};

use crate::control::work;
use crate::lp::{change, column, domain, formulation, map};
use crate::model::column as core_column;
use crate::model::{level, row as core_row};

/// Activity-based bound propagator over a formulation's active and held rows.
///
/// Computes exact `i128` row activities in canonical row order, rounding integer column bounds
/// inwards and continuous column bounds outwards, and stops between rows once work reaches
/// `grain`.
#[derive(Clone, Copy, Debug)]
pub struct Propagator<'a> {
    formulation: &'a formulation::Formulation,
    level: level::Id,
    weights: work::Weights,
    grain: work::Grain,
}

impl<'a> Propagator<'a> {
    pub(crate) const PASSES: usize = 4;

    /// Creates a propagator for `formulation` at `level`, priced with `weights` and capped per
    /// run by `grain`.
    pub fn new(
        formulation: &'a formulation::Formulation,
        level: level::Id,
        weights: work::Weights,
        grain: work::Grain,
    ) -> Propagator<'a> {
        Propagator {
            formulation,
            level,
            weights,
            grain,
        }
    }

    /// Runs propagation over `start`, respecting free-side steering flags `free` per column slot.
    ///
    /// When `free` is empty, delegates directly to [`Propagator::run`].
    pub fn run_sided(
        &self,
        engine: &engine::Engine,
        start: &domain::Domain,
        free: &[engine_column::Steering],
    ) -> Propagated {
        self.run_sided_changed(engine, start, free, None)
    }

    /// Runs incremental propagation over `start`, respecting free-side steering flags `free` per
    /// column slot, seeding pass 0 from `changed` when provided.
    ///
    /// When `changed` is `None`, pass 0 sweeps all active and held rows and subsequent passes
    /// visit only rows incident to columns tightened since those rows were last scanned. When
    /// `changed` is `Some(columns)`, pass 0 visits only rows incident to `columns` (plus
    /// downstream rows awakened in canonical order). When `free` is empty, delegates directly to
    /// [`Propagator::run_changed`].
    pub fn run_sided_changed(
        &self,
        engine: &engine::Engine,
        start: &domain::Domain,
        free: &[engine_column::Steering],
        changed: Option<&[column::Id]>,
    ) -> Propagated {
        match free.is_empty() {
            true => self.run_changed(engine, start, changed),
            false => sided::Sided::new(self).run_changed(engine, start, free, changed),
        }
    }

    /// Runs exact activity-based bound propagation starting from `start` against row bounds in
    /// `engine` and held problem rows.
    pub fn run(&self, engine: &engine::Engine, start: &domain::Domain) -> Propagated {
        self.run_changed(engine, start, None)
    }

    /// Runs incremental exact activity-based bound propagation starting from `start`, seeding
    /// pass 0 from `changed` when provided.
    ///
    /// Passing `Some(&[])` returns immediately with zero work and [`Completion::Complete`].
    /// Passing `Some(columns)` assumes every row not incident to `columns` is already at a
    /// propagation fixpoint on `start`.
    pub fn run_changed(
        &self,
        engine: &engine::Engine,
        start: &domain::Domain,
        changed: Option<&[column::Id]>,
    ) -> Propagated {
        boxed::Boxed::new(self).run_changed(engine, start, changed)
    }

    pub(crate) fn formulation(&self) -> &'a formulation::Formulation {
        self.formulation
    }

    pub(crate) fn level(&self) -> level::Id {
        self.level
    }

    pub(crate) fn weights(&self) -> work::Weights {
        self.weights
    }

    pub(crate) fn grain(&self) -> work::Grain {
        self.grain
    }

    pub(crate) fn unchanged(start: &domain::Domain) -> Propagated {
        Propagated::Tightened {
            domain: start.clone(),
            changes: Vec::new(),
            log: Vec::new(),
            touched: 0,
            completion: Completion::Complete,
        }
    }

    // The sides a reading moved, each with its new and previous value. Every value lies within
    // the start box, which is in 64 bits, so none is left out.
    pub(crate) fn derived(
        (lower, upper): (i128, i128),
        (next_lower, next_upper): (i128, i128),
    ) -> impl Iterator<Item = (bound::Side, i64, i64)> {
        let raised = (next_lower > lower)
            .then(|| {
                Some((
                    bound::Side::Lower,
                    i64::try_from(next_lower).ok()?,
                    i64::try_from(lower).ok()?,
                ))
            })
            .flatten();
        let lowered = (next_upper < upper)
            .then(|| {
                Some((
                    bound::Side::Upper,
                    i64::try_from(next_upper).ok()?,
                    i64::try_from(upper).ok()?,
                ))
            })
            .flatten();

        raised.into_iter().chain(lowered)
    }

    pub(crate) fn finish(
        start: &domain::Domain,
        map: &map::Map,
        boxes: Cow<'_, [domain::Interval]>,
        log: Vec<Derived>,
        touched: u64,
        completion: Completion,
    ) -> Propagated {
        match boxes {
            Cow::Borrowed(_) => Propagated::Tightened {
                domain: start.clone(),
                changes: Vec::new(),
                log,
                touched,
                completion,
            },
            Cow::Owned(boxes) => {
                let changes: Vec<change::Change> = map
                    .columns()
                    .zip(start.boxes())
                    .zip(&boxes)
                    .flat_map(|(((id, _), old), next)| {
                        let raised = (next.lower() > old.lower())
                            .then(|| change::Change::new(id, bound::Side::Lower, next.lower()));
                        let lowered = (next.upper() < old.upper())
                            .then(|| change::Change::new(id, bound::Side::Upper, next.upper()));

                        raised.into_iter().chain(lowered)
                    })
                    .collect();

                Propagated::Tightened {
                    domain: start.reboxed(boxes),
                    changes,
                    log,
                    touched,
                    completion,
                }
            }
        }
    }
}

/// Whether a [`Propagator`] run reached a fixpoint or stopped early at a pass or work cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Completion {
    /// Every dirty row was scanned to a fixpoint without hitting the work grain or pass cap.
    Complete,
    /// Propagation stopped early because the work grain or pass limit was reached with dirty
    /// rows still pending.
    Truncated,
}

/// One bound tightening step derived during a [`Propagator`] run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Derived {
    column: column::Id,
    side: bound::Side,
    value: i64,
    previous: i64,
    source: Line,
    pass: u32,
    start: usize,
}

impl Derived {
    /// Creates a derived tightening record for `(column, side)` moving from `previous` to `value`.
    pub fn new(
        column: column::Id,
        side: bound::Side,
        value: i64,
        previous: i64,
        source: Line,
        pass: u32,
        start: usize,
    ) -> Derived {
        Derived {
            column,
            side,
            value,
            previous,
            source,
            pass,
            start,
        }
    }

    /// Returns the tightened node LP column.
    pub fn column(&self) -> column::Id {
        self.column
    }

    /// Returns which side of the column box was tightened.
    pub fn side(&self) -> bound::Side {
        self.side
    }

    /// Returns the newly derived bound value.
    pub fn value(&self) -> i64 {
        self.value
    }

    /// Returns the previous bound value replaced by this tightening.
    pub fn previous(&self) -> i64 {
        self.previous
    }

    /// Returns the row line whose reading produced this tightening.
    pub fn source(&self) -> Line {
        self.source
    }

    /// Returns the zero-based propagation pass index in which this tightening was derived.
    pub fn pass(&self) -> u32 {
        self.pass
    }

    /// Returns the log index where the source row's reading began.
    pub fn start(&self) -> usize {
        self.start
    }
}

/// A row inspected by [`Propagator`]: either loaded in the engine or held out of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Line {
    /// Row currently active in the LP engine.
    Row(engine_row::Id),
    /// Problem row currently held out of the LP engine.
    Held(core_row::Id),
}

/// Conflict witness identifying what emptied a node box during propagation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Emptied {
    /// A row's activity interval failed to intersect its range.
    Line {
        /// Conflicting row line.
        line: Line,
        /// Pass in which infeasibility was detected.
        pass: u32,
    },
    /// A column's derived bounds crossed while scanning a row.
    Column {
        /// Column whose lower bound exceeded its upper bound.
        column: column::Id,
        /// Row line being scanned when the crossing occurred.
        line: Line,
        /// Pass in which infeasibility was detected.
        pass: u32,
    },
}

impl Emptied {
    /// Returns the pass index in which the box became empty.
    pub fn pass(&self) -> u32 {
        match self {
            Emptied::Line { pass, .. } | Emptied::Column { pass, .. } => *pass,
        }
    }
}

/// Outcome of a [`Propagator`] run over a node domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Propagated {
    /// Every scanned row remains feasible; carries the narrowed domain, net changes, derivation
    /// log, nonzero entries read, and whether propagation reached a fixpoint.
    Tightened {
        /// Tightened column domain.
        domain: domain::Domain,
        /// Net column bound changes relative to the starting domain.
        changes: Vec<change::Change>,
        /// Chronological log of all derived tightenings.
        log: Vec<Derived>,
        /// Number of matrix entries read.
        touched: u64,
        /// Whether propagation completed to a fixpoint or stopped early.
        completion: Completion,
    },
    /// Some row or column became infeasible.
    Empty {
        /// Number of matrix entries read before infeasibility.
        touched: u64,
        /// Conflict source that emptied the box.
        source: Emptied,
        /// Tightenings derived earlier in the run before the conflict.
        log: Vec<Derived>,
    },
}

impl Propagated {
    /// Returns the number of nonzero row entries read during propagation.
    pub fn touched(&self) -> u64 {
        match self {
            Propagated::Tightened { touched, .. } | Propagated::Empty { touched, .. } => *touched,
        }
    }

    /// Returns whether propagation reached a fixpoint or stopped early.
    ///
    /// Returns [`Completion::Complete`] for [`Propagated::Empty`].
    pub fn completion(&self) -> Completion {
        match self {
            Propagated::Tightened { completion, .. } => *completion,
            Propagated::Empty { .. } => Completion::Complete,
        }
    }
}

/// Exact integer quotient rounding for activity-based bound derivation.
///
/// Rounds integer column bounds inwards and continuous column bounds outwards so valid solutions
/// are never excluded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rounding;

impl Rounding {
    /// Computes `bound / a` as a valid lower bound on `x` for integrality `kind`.
    pub fn up(bound: i128, a: i128, kind: core_column::Integrality) -> i128 {
        let (numerator, denominator) = match a > 0 {
            true => (bound, a),
            false => (-bound, -a),
        };

        match kind {
            core_column::Integrality::Integer => -(-numerator).div_euclid(denominator),
            core_column::Integrality::Continuous => numerator.div_euclid(denominator),
        }
    }

    /// Computes `bound / a` as a valid upper bound on `x` for integrality `kind`.
    pub fn down(bound: i128, a: i128, kind: core_column::Integrality) -> i128 {
        let (numerator, denominator) = match a > 0 {
            true => (bound, a),
            false => (-bound, -a),
        };

        match kind {
            core_column::Integrality::Integer => numerator.div_euclid(denominator),
            core_column::Integrality::Continuous => -(-numerator).div_euclid(denominator),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use milp_simplex::{basis, bound, column as engine_column, outcome, row as engine_row, solve};

    use crate::control::work;
    use crate::cut;
    use crate::lp::{self, boxes, change, column, domain, formulation, propagation, trail};
    use crate::model::column as core_column;
    use crate::model::row as core_row;
    use crate::model::{builder, level, problem};
    use crate::space::{hold, node, validity};
    use crate::testing::rng;

    fn grain(units: u64) -> work::Grain {
        let units = work::Units::new(units);
        work::Grain::new(units, units)
    }

    fn make_random_problem(
        draw: &mut rng::Rng,
        allow_free: bool,
    ) -> (Arc<problem::MipProblem>, Vec<core_row::Id>) {
        let ncols = draw.range(4, 12) as usize;
        let mut built = builder::Builder::new();
        let mut cols = Vec::with_capacity(ncols);

        for _ in 0..ncols {
            let kind = match draw.range(0, 4) {
                0 => core_column::Integrality::Continuous,
                _ => core_column::Integrality::Integer,
            };
            let col_id = if allow_free && draw.range(0, 3) == 0 {
                let free_lower = draw.range(0, 2) == 0;
                let free_upper = !free_lower || draw.range(0, 2) == 0;
                let lower = if free_lower {
                    core_column::Side::Free
                } else {
                    core_column::Side::Finite(draw.range(0, 4) as i64 - 2)
                };
                let upper = if free_upper {
                    core_column::Side::Free
                } else {
                    let min_upper = match lower {
                        core_column::Side::Free => -2,
                        core_column::Side::Finite(l) => l + 1,
                    };
                    core_column::Side::Finite(min_upper + draw.range(1, 8) as i64)
                };
                let col = core_column::Column::sided(lower, upper, kind).unwrap();
                built.sided(col).unwrap()
            } else {
                let (lo, hi) = if kind == core_column::Integrality::Integer && draw.range(0, 2) == 0
                {
                    (0_i64, 1_i64)
                } else {
                    let lo = draw.range(0, 5) as i64 - 2;
                    let hi = lo + draw.range(1, 9) as i64;
                    (lo, hi)
                };
                built
                    .column(engine_column::Bounds::new(lo, hi).unwrap(), kind)
                    .unwrap()
            };
            cols.push(col_id);
        }

        let nrows = draw.range(5, 16) as usize;
        let mut row_ids = Vec::with_capacity(nrows);
        let mut tag = 0_u32;

        // Add a couple of 2-column cascade rows to reliably trigger multi-pass propagation.
        let cascade_rows = draw.range(1, 3) as usize;
        for k in 0..cascade_rows.min(ncols.saturating_sub(1)) {
            let c1 = *cols.get(k).unwrap();
            let c2 = *cols.get(k + 1).unwrap();
            let a1 = if draw.range(0, 1) == 0 { 1 } else { -1 } * draw.range(1, 3) as i64;
            let a2 = if draw.range(0, 1) == 0 { 1 } else { -1 } * draw.range(1, 3) as i64;
            let rhs = draw.range(0, 6) as i64 - 2;
            let range = match draw.range(0, 2) {
                0 => engine_row::Range::AtMost(rhs),
                1 => engine_row::Range::AtLeast(rhs),
                _ => engine_row::Range::Equal(rhs),
            };
            if let Ok(id) = built.row(
                vec![(c1, a1), (c2, a2)],
                range,
                core_row::Origin::Model(core_row::Tag::new(tag)),
            ) {
                row_ids.push(id);
                tag += 1;
            }
        }

        for _ in row_ids.len()..nrows {
            let k = draw.range(2, ncols.min(5) as u64) as usize;
            let mut chosen = BTreeSet::new();
            while chosen.len() < k {
                chosen.insert(draw.range(0, (ncols - 1) as u64) as usize);
            }
            let terms: Vec<(core_column::Id, i64)> = chosen
                .into_iter()
                .map(|slot| {
                    let mag = draw.range(1, 5) as i64;
                    let sign = if draw.range(0, 1) == 0 { 1 } else { -1 };
                    (*cols.get(slot).unwrap(), mag * sign)
                })
                .collect();
            let rhs = draw.range(0, 20) as i64 - 8;
            let range = match draw.range(0, 3) {
                0 => engine_row::Range::AtMost(rhs),
                1 => engine_row::Range::AtLeast(rhs),
                2 => engine_row::Range::Equal(rhs),
                _ => {
                    let width = draw.range(1, 10) as i64;
                    engine_row::Range::Between(engine_row::Between::new(rhs, rhs + width).unwrap())
                }
            };
            if let Ok(id) = built.row(
                terms,
                range,
                core_row::Origin::Model(core_row::Tag::new(tag)),
            ) {
                row_ids.push(id);
                tag += 1;
            }
        }

        let obj = built.objective(vec![(*cols.first().unwrap(), 1)]).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

        (Arc::new(built.build()), row_ids)
    }

    fn tighten_random_columns(
        draw: &mut rng::Rng,
        node_lp: &mut lp::NodeLp,
        cols: &[column::Id],
    ) -> Option<Vec<column::Id>> {
        let count = draw.range(1, 3.min(cols.len() as u64)) as usize;
        let mut changed = Vec::new();
        for _ in 0..count {
            let col = *cols.get(draw.range(0, (cols.len() - 1) as u64) as usize)?;
            let (lo, hi) = node_lp.trail().current(col)?;
            if lo >= hi {
                continue;
            }
            let steer = node_lp.trail().steered(col).steering((lo, hi));
            let side = match (steer.lower, steer.upper, draw.range(0, 1) == 0) {
                (true, false, _) => bound::Side::Lower,
                (false, true, _) => bound::Side::Upper,
                (_, _, true) => bound::Side::Lower,
                (_, _, false) => bound::Side::Upper,
            };
            let val = match side {
                bound::Side::Lower => {
                    if steer.lower {
                        let top = if steer.upper { 4 } else { hi.min(10) };
                        top - draw.range(0, 4) as i64
                    } else {
                        let span = (hi - lo).min(10) as u64;
                        lo + draw.range(1, span.max(1)) as i64
                    }
                }
                bound::Side::Upper => {
                    if steer.upper {
                        let bot = if steer.lower { -4 } else { lo.max(-10) };
                        bot + draw.range(0, 4) as i64
                    } else {
                        let span = (hi - lo).min(10) as u64;
                        hi - draw.range(1, span.max(1)) as i64
                    }
                }
            };
            let c = change::Change::new(col, side, val);
            match node_lp.tighten(&[c], trail::Reason::Branch, 1) {
                Ok(lp::Arrival::Ready) => changed.push(col),
                Ok(lp::Arrival::Empty) | Err(_) => return None,
            }
        }

        (!changed.is_empty()).then_some(changed)
    }

    fn run_differential_case(seed: u64, allow_free: bool) -> bool {
        let mut draw = rng::Rng::new(seed, if allow_free { 991 } else { 317 });
        let (problem, row_ids) = make_random_problem(&mut draw, allow_free);

        // Hold out a random subset of rows on boxed problems to exercise incident_held too.
        let held_out: Vec<core_row::Id> = if !allow_free && !row_ids.is_empty() {
            row_ids
                .iter()
                .copied()
                .filter(|_| draw.range(0, 2) == 0)
                .collect()
        } else {
            Vec::new()
        };

        let Ok(form) = formulation::Formulation::holding_sided(problem, &held_out, None) else {
            return false;
        };
        assert!(form.incident_consistent());

        let mut node_lp = lp::NodeLp::new(form);
        let cols: Vec<column::Id> = node_lp
            .formulation()
            .map()
            .columns()
            .map(|(id, _)| id)
            .collect();

        // Optionally append 1-2 cuts and/or reload a held row before settling to fixpoint.
        let cuts_to_add = draw.range(0, 2);
        for _ in 0..cuts_to_add {
            let k = draw.range(2, cols.len().min(4) as u64) as usize;
            let mut chosen = BTreeSet::new();
            while chosen.len() < k {
                chosen.insert(draw.range(0, (cols.len() - 1) as u64) as usize);
            }
            let terms: Vec<(column::Id, i64)> = chosen
                .into_iter()
                .map(|slot| {
                    let sign = if draw.range(0, 1) == 0 { 1 } else { -1 };
                    (*cols.get(slot).unwrap(), sign * draw.range(1, 4) as i64)
                })
                .collect();
            let upper = draw.range(0, 12) as i64 - 4;
            let before_epoch = node_lp.formulation().row_epoch();
            let validity = node_lp.formulation().problem().validity();
            if let Ok(lp::Appended::Applied(_)) = node_lp.append(&terms, upper, validity, None) {
                assert_ne!(node_lp.formulation().row_epoch(), before_epoch);
                assert!(node_lp.formulation().incident_consistent());
            }
        }
        if !held_out.is_empty() && draw.range(0, 1) == 0 {
            let to_load = vec![*held_out.first().unwrap()];
            let before_epoch = node_lp.formulation().row_epoch();
            if let Ok(loaded) = node_lp.reload(&to_load)
                && !loaded.is_empty()
            {
                assert_ne!(node_lp.formulation().row_epoch(), before_epoch);
                assert!(node_lp.formulation().incident_consistent());
            }
        }

        let level = level::Id::new(0);
        let weights = work::Weights::default();
        let uncapped = grain(u64::MAX);

        // Reach a complete fixpoint domain first (repeating passes if > 4 passes are needed).
        for _ in 0..8 {
            let steering = node_lp.trail().steering();
            let (formulation, engine) = node_lp.parts();
            let Some(start) = domain::Domain::read(engine, formulation.map(), steering.clone())
            else {
                return false;
            };
            let prop = propagation::Propagator::new(formulation, level, weights, uncapped)
                .run_sided(engine, &start, &steering);
            match prop {
                propagation::Propagated::Empty { .. } => return false,
                propagation::Propagated::Tightened {
                    changes,
                    log,
                    completion,
                    ..
                } => {
                    if !changes.is_empty()
                        && node_lp.propagate(&changes, &log, 0) != Ok(lp::Arrival::Ready)
                    {
                        return false;
                    }
                    if completion == propagation::Completion::Complete {
                        break;
                    }
                }
            }
        }

        // Confirm we actually reached a fixpoint.
        {
            let steering = node_lp.trail().steering();
            let (formulation, engine) = node_lp.parts();
            let Some(start) = domain::Domain::read(engine, formulation.map(), steering.clone())
            else {
                return false;
            };
            let check = propagation::Propagator::new(formulation, level, weights, uncapped)
                .run_sided(engine, &start, &steering);
            match check {
                propagation::Propagated::Tightened {
                    changes,
                    completion: propagation::Completion::Complete,
                    ..
                } if changes.is_empty() => {}
                _ => return false,
            }
        }

        // Now apply 1..=3 random column tightenings and compare full vs incremental!
        let mark = node_lp.mark();
        let Some(changed) = tighten_random_columns(&mut draw, &mut node_lp, &cols) else {
            let _ = node_lp.undo(mark);
            return false;
        };

        let steering = node_lp.trail().steering();
        let (formulation, engine) = node_lp.parts();
        let Some(start) = domain::Domain::read(engine, formulation.map(), steering.clone()) else {
            return false;
        };
        let propagator = propagation::Propagator::new(formulation, level, weights, uncapped);
        let full = propagator.run_sided(engine, &start, &steering);
        let incremental = propagator.run_sided_changed(engine, &start, &steering, Some(&changed));

        assert!(
            incremental.touched() <= full.touched(),
            "seed {seed} (free={allow_free}): incremental touched {} > full touched {}",
            incremental.touched(),
            full.touched()
        );

        match (&full, &incremental) {
            (
                propagation::Propagated::Empty {
                    source: full_src,
                    log: full_log,
                    ..
                },
                propagation::Propagated::Empty {
                    source: inc_src,
                    log: inc_log,
                    ..
                },
            ) => {
                assert_eq!(inc_src, full_src, "seed {seed} (free={allow_free})");
                assert_eq!(inc_log, full_log, "seed {seed} (free={allow_free})");
            }
            (
                propagation::Propagated::Tightened {
                    domain: full_dom,
                    changes: full_changes,
                    log: full_log,
                    completion: full_comp,
                    ..
                },
                propagation::Propagated::Tightened {
                    domain: inc_dom,
                    changes: inc_changes,
                    log: inc_log,
                    completion: inc_comp,
                    ..
                },
            ) => {
                assert_eq!(inc_dom, full_dom, "seed {seed} (free={allow_free})");
                assert_eq!(inc_changes, full_changes, "seed {seed} (free={allow_free})");
                assert_eq!(inc_log, full_log, "seed {seed} (free={allow_free})");
                assert_eq!(inc_comp, full_comp, "seed {seed} (free={allow_free})");

                // Verify trail replay (debug Replay::check) succeeds on incremental derivation log.
                if !inc_changes.is_empty() {
                    assert_eq!(
                        node_lp.propagate(inc_changes, inc_log, 1),
                        Ok(lp::Arrival::Ready),
                        "seed {seed} (free={allow_free})"
                    );
                    assert!(node_lp.consistent());
                }
            }
            _ => panic!(
                "seed {seed} (free={allow_free}): verdict mismatch: full={full:?}, inc={incremental:?}"
            ),
        }

        true
    }

    #[test]
    fn incremental_matches_full_sweep_across_1000_random_seeds() {
        let mut boxed_tested = 0_u64;
        let mut seed = 0_u64;
        while boxed_tested < 500 {
            if run_differential_case(seed, false) {
                boxed_tested += 1;
            }
            seed += 1;
            assert!(seed < 50_000, "too few feasible boxed seeds");
        }

        let mut sided_tested = 0_u64;
        let mut free_seed = 100_000_u64;
        while sided_tested < 500 {
            if run_differential_case(free_seed, true) {
                sided_tested += 1;
            }
            free_seed += 1;
            assert!(free_seed < 200_000, "too few feasible free-side seeds");
        }

        assert_eq!(boxed_tested + sided_tested, 1_000);
    }

    #[test]
    fn empty_changed_slice_returns_immediately_with_zero_work() {
        let mut draw = rng::Rng::new(42, 7);
        let (problem, _) = make_random_problem(&mut draw, false);
        let form = formulation::Formulation::new(problem).unwrap();
        let mut node_lp = lp::NodeLp::new(form);
        let steering = node_lp.trail().steering();
        let (formulation, engine) = node_lp.parts();
        let start = domain::Domain::read(engine, formulation.map(), steering.clone()).unwrap();
        let prop = propagation::Propagator::new(
            formulation,
            level::Id::new(0),
            work::Weights::default(),
            grain(u64::MAX),
        )
        .run_sided_changed(engine, &start, &steering, Some(&[]));

        assert_eq!(prop.touched(), 0);
        assert_eq!(prop.completion(), propagation::Completion::Complete);
        assert!(matches!(
            prop,
            propagation::Propagated::Tightened {
                ref changes,
                ref log,
                ..
            } if changes.is_empty() && log.is_empty()
        ));
    }

    #[test]
    fn grain_cap_and_pass_cap_report_truncated_completion() {
        // Chain of 6 equalities: x0 = x1 = x2 = x3 = x4 = x5, ordered in reverse so each pass
        // advances only one step (needs 5 passes > PASSES=4 to converge!).
        let mut built = builder::Builder::new();
        let cols: Vec<_> = (0..6)
            .map(|_| {
                built
                    .column(
                        engine_column::Bounds::new(0, 10).unwrap(),
                        core_column::Integrality::Integer,
                    )
                    .unwrap()
            })
            .collect();
        for i in (0..5).rev() {
            built
                .row(
                    vec![(*cols.get(i).unwrap(), 1), (*cols.get(i + 1).unwrap(), -1)],
                    engine_row::Range::Equal(0),
                    core_row::Origin::Model(core_row::Tag::new(i as u32)),
                )
                .unwrap();
        }
        let obj = built.objective(vec![(*cols.first().unwrap(), 1)]).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

        let form = formulation::Formulation::new(Arc::new(built.build())).unwrap();
        let mut node_lp = lp::NodeLp::new(form);
        let x0 = node_lp
            .formulation()
            .column(*cols.first().unwrap())
            .unwrap();
        assert_eq!(
            node_lp.tighten(
                &[change::Change::new(x0, bound::Side::Lower, 5)],
                trail::Reason::Branch,
                1
            ),
            Ok(lp::Arrival::Ready)
        );

        let steering = node_lp.trail().steering();
        let (formulation, engine) = node_lp.parts();
        let start = domain::Domain::read(engine, formulation.map(), steering.clone()).unwrap();

        // Pass cap hit (5-step chain exceeds PASSES = 4).
        let pass_capped = propagation::Propagator::new(
            formulation,
            level::Id::new(0),
            work::Weights::default(),
            grain(u64::MAX),
        )
        .run_changed(engine, &start, Some(&[x0]));
        assert_eq!(pass_capped.completion(), propagation::Completion::Truncated);

        // Grain cap hit on tiny grain.
        let weights = work::Weights {
            propagation_per_64: 64,
            ..work::Weights::default()
        };
        let grain_capped =
            propagation::Propagator::new(formulation, level::Id::new(0), weights, grain(1))
                .run_changed(engine, &start, None);
        assert_eq!(
            grain_capped.completion(),
            propagation::Completion::Truncated
        );
    }

    #[test]
    fn incident_index_and_row_epoch_stay_consistent_across_all_mutations() {
        let mut built = builder::Builder::new();
        let c0 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let c1 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let r0 = built
            .row(
                vec![(c0, 1), (c1, 1)],
                engine_row::Range::AtMost(12),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
        let r1 = built
            .row(
                vec![(c0, 2), (c1, -1)],
                engine_row::Range::AtMost(8),
                core_row::Origin::Model(core_row::Tag::new(1)),
            )
            .unwrap();
        let obj = built.objective(vec![(c0, 1)]).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

        let problem = Arc::new(built.build());
        let form = formulation::Formulation::holding(problem, &[r1]).unwrap();
        assert!(form.incident_consistent());
        let mut node_lp = lp::NodeLp::new(form);
        let lp_c0 = node_lp.formulation().column(c0).unwrap();
        let lp_c1 = node_lp.formulation().column(c1).unwrap();

        // Initial state: r0 active, r1 held.
        assert_eq!(node_lp.formulation().row_count(), 1);
        assert_eq!(node_lp.formulation().held_count(), 1);
        assert_eq!(node_lp.formulation().incident_rows(lp_c0), &[0]);
        assert_eq!(node_lp.formulation().incident_held(lp_c0), &[0]);
        let mut prev_epoch = node_lp.formulation().row_epoch();

        // Append pooled cut.
        let cut_ref = cut::RowRef::Pool(cut::PoolRef::new(0));
        let every = node_lp.formulation().problem().validity();
        let appended = node_lp
            .append(&[(lp_c0, 1), (lp_c1, 2)], 15, every, Some(cut_ref))
            .unwrap();
        assert!(matches!(appended, lp::Appended::Applied(_)));
        assert!(node_lp.formulation().incident_consistent());
        assert_eq!(node_lp.formulation().incident_rows(lp_c0), &[0, 1]);
        assert_ne!(node_lp.formulation().row_epoch(), prev_epoch);
        prev_epoch = node_lp.formulation().row_epoch();

        // Deactivate & reactivate cut.
        node_lp.deactivate(&[cut_ref]).unwrap();
        assert_ne!(node_lp.formulation().row_epoch(), prev_epoch);
        prev_epoch = node_lp.formulation().row_epoch();
        node_lp.reactivate(&[cut_ref]).unwrap();
        assert_ne!(node_lp.formulation().row_epoch(), prev_epoch);
        prev_epoch = node_lp.formulation().row_epoch();

        // Rescope cut.
        node_lp.rescope(cut_ref, validity::Validity::below(node::NodeId::new(0, 1)));
        assert_ne!(node_lp.formulation().row_epoch(), prev_epoch);
        prev_epoch = node_lp.formulation().row_epoch();

        // Reload held row r1.
        let loaded = node_lp.reload(&[r1]).unwrap();
        assert_eq!(loaded.len(), 1);
        assert!(node_lp.formulation().incident_consistent());
        assert_eq!(node_lp.formulation().held_count(), 0);
        assert_eq!(node_lp.formulation().incident_rows(lp_c0), &[0, 1, 2]);
        assert_ne!(node_lp.formulation().row_epoch(), prev_epoch);
        prev_epoch = node_lp.formulation().row_epoch();

        // Hold r0 in place, then reload it back (exercises sort_by_key on rows!).
        let current_boxes = boxes::Boxes::read(&node_lp, &[]).unwrap();
        let (_, held_count) = node_lp.hold_in_place(&[r0], &current_boxes).unwrap();
        assert_eq!(held_count, 1);
        assert!(node_lp.formulation().incident_consistent());
        assert_eq!(node_lp.formulation().held_count(), 1);
        assert_ne!(node_lp.formulation().row_epoch(), prev_epoch);
        prev_epoch = node_lp.formulation().row_epoch();

        let reloaded = node_lp.reload(&[r0]).unwrap();
        assert_eq!(reloaded.len(), 1);
        assert!(node_lp.formulation().incident_consistent());
        assert_eq!(node_lp.formulation().held_count(), 0);
        assert_ne!(node_lp.formulation().row_epoch(), prev_epoch);
        prev_epoch = node_lp.formulation().row_epoch();

        // Switch (full engine rebuild) holding r1 out.
        let current_boxes = boxes::Boxes::read(&node_lp, &[]).unwrap();
        let _ = node_lp
            .switch(&[r1], &current_boxes, work::Weights::default())
            .unwrap();
        assert!(node_lp.formulation().incident_consistent());
        assert_eq!(node_lp.formulation().held_count(), 1);
        assert_ne!(node_lp.formulation().row_epoch(), prev_epoch);
    }

    #[test]
    fn lineage_transition_bumps_row_epoch_only_when_scoped_row_activity_changes() {
        let mut built = builder::Builder::new();
        let c0 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let c1 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(c0, 1), (c1, 1)],
                engine_row::Range::AtMost(12),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
        let obj = built.objective(vec![(c0, 1)]).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

        let form = formulation::Formulation::new(Arc::new(built.build())).unwrap();
        let mut node_lp = lp::NodeLp::new(form);
        let lp_c0 = node_lp.formulation().column(c0).unwrap();
        let lp_c1 = node_lp.formulation().column(c1).unwrap();

        let epoch = node::NodeId::epoch_of(level::Id::new(0), 0);
        let root_id = node::NodeId::new(epoch, 0);
        let left_id = node::NodeId::new(epoch, 1);
        let left_child_id = node::NodeId::new(epoch, 2);
        let right_id = node::NodeId::new(epoch, 3);

        let root_lineage = node::Lineage::root(root_id);
        let left_lineage = root_lineage.child(left_id);
        let left_child_lineage = left_lineage.child(left_child_id);
        let right_lineage = root_lineage.child(right_id);

        // With no scoped rows, lineage changes leave row_epoch untouched.
        let before = node_lp.formulation().row_epoch();
        node_lp.at(root_lineage.clone());
        assert_eq!(node_lp.formulation().row_epoch(), before);
        node_lp.at(left_lineage.clone());
        assert_eq!(node_lp.formulation().row_epoch(), before);

        // Append a local cut scoped below `left_id` (active on `left_lineage` and descendants).
        let cut_ref = cut::RowRef::Local(cut::LocalRef::new(0));
        let appended = node_lp
            .append(
                &[(lp_c0, 1), (lp_c1, 1)],
                8,
                validity::Validity::below(left_id),
                Some(cut_ref),
            )
            .unwrap();
        assert!(matches!(appended, lp::Appended::Applied(_)));
        let after_append = node_lp.formulation().row_epoch();

        // Moving to a descendant keeps the scoped row active: epoch stays equal.
        node_lp.at(left_child_lineage);
        assert_eq!(node_lp.formulation().row_epoch(), after_append);

        // Moving off `left_id` deactivates the scoped row: epoch must bump.
        node_lp.at(right_lineage.clone());
        let after_leave = node_lp.formulation().row_epoch();
        assert_ne!(after_leave, after_append);

        // Moving to another lineage where it remains inactive: epoch stays equal.
        node_lp.at(root_lineage.clone());
        assert_eq!(node_lp.formulation().row_epoch(), after_leave);

        // Moving back under `left_id` reactivates the scoped row: epoch must bump.
        node_lp.at(left_lineage.clone());
        let after_reenter = node_lp.formulation().row_epoch();
        assert_ne!(after_reenter, after_leave);

        // Rescoping the cut back to global clears scoped_rows so lineage changes stop bumping.
        let global = node_lp.formulation().problem().validity();
        node_lp.rescope(cut_ref, global);
        let after_rescope = node_lp.formulation().row_epoch();
        assert_ne!(after_rescope, after_reenter);
        node_lp.at(right_lineage);
        assert_eq!(node_lp.formulation().row_epoch(), after_rescope);
        node_lp.at(left_lineage);
        assert_eq!(node_lp.formulation().row_epoch(), after_rescope);
    }

    #[test]
    fn renew_bumps_row_epoch_when_trail_ranges_are_rewound() {
        let mut built = builder::Builder::new();
        let c0 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let c1 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let r0 = built
            .row(
                vec![(c0, 1), (c1, 1)],
                engine_row::Range::AtMost(12),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
        let obj = built.objective(vec![(c0, 1)]).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

        let form = formulation::Formulation::new(Arc::new(built.build())).unwrap();
        let mut node_lp = lp::NodeLp::new(form);
        let solved = node_lp
            .engine_mut()
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(u32::MAX),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            })
            .unwrap();
        assert!(matches!(solved, outcome::Outcome::Optimal(_)));

        let mark = node_lp.mark();
        let snapshot = node_lp.engine().basis(basis::Weights::Keep);
        let epoch_at_mark = node_lp.formulation().row_epoch();

        // Restrict r0's upper range on the trail via `cap`.
        node_lp
            .cap(
                level::Id::new(0),
                &hold::Effect::new(Vec::new(), vec![(r0, 6)]),
            )
            .unwrap();
        let epoch_after_cap = node_lp.formulation().row_epoch();
        assert_ne!(epoch_after_cap, epoch_at_mark);

        // Renewing back to `mark` rewinds the trail range restriction and must bump row_epoch.
        node_lp.renew(mark, &snapshot).unwrap();
        let epoch_after_renew = node_lp.formulation().row_epoch();
        assert_ne!(epoch_after_renew, epoch_after_cap);

        // Renewing again when no trail ranges were added does not bump row_epoch.
        node_lp.renew(mark, &snapshot).unwrap();
        assert_eq!(node_lp.formulation().row_epoch(), epoch_after_renew);
    }
}
