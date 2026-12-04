//! Lazy-read opener-drop improvement pass closing active opening columns one at a time.

pub(crate) mod board {
    //! Keep the drop move's point with a trail of every value it set and each opening column's gated columns in use, because a drop is tried whole and taken back when it does not lower the level.

    use milp_core::model::level;
    use milp_core::space::point;

    use crate::heur::improvement;
    use crate::heur::opendrop::{self, reading};

    // The point the drop move stands at, in i128, with the rows' activities at it
    // (`activity::Activity`); each opening column's gated columns away from zero; each column's costs
    // at the level and, unless only the level's own value is kept, at each later level, with the
    // point's value at each; and a trail of the values set, so a move can be taken back. Every entry
    // it reads is counted.
    #[derive(Clone, Debug)]
    pub(crate) struct Board<'l> {
        spec: BoardSpec<'l>,
        reading: reading::Reading<'l>,
        rows: activity::Activity<'l>,
        state: BoardState,
    }

    #[derive(Clone, Debug)]
    struct BoardSpec<'l> {
        layout: &'l improvement::Layout,
        priced: Vec<Vec<PricedTerm>>,
    }

    #[derive(Clone, Copy, Debug)]
    struct PricedTerm {
        level: usize,
        cost: i64,
    }

    #[derive(Clone, Debug)]
    struct BoardState {
        x: Vec<i128>,
        users: Vec<Vec<usize>>,
        values: Vec<i128>,
        trail: Vec<TrailEntry>,
        read: u64,
    }

    #[derive(Clone, Copy, Debug)]
    struct TrailEntry {
        column: usize,
        previous: i128,
    }

    impl<'l> Board<'l> {
        // The point over the layout, its value at the level and, unless `keep` says the level's own
        // value alone, at each later level; the width and every objective read counted.
        pub(crate) fn new(
            layout: &'l improvement::Layout,
            reading: reading::Reading<'l>,
            x: Vec<i128>,
            level: level::Id,
            keep: opendrop::Keep,
        ) -> Board<'l> {
            let problem = layout.problem();
            let width = layout.width();
            let mut read = width as u64;
            let mut priced: Vec<Vec<PricedTerm>> = vec![Vec::new(); width];
            let mut values: Vec<i128> = Vec::new();
            let levels = match keep {
                opendrop::Keep::Own => 1,
                opendrop::Keep::Lexicographic => usize::MAX,
            };
            for (at, (_, listed)) in problem
                .objectives()
                .levels()
                .filter(|(id, _)| id.slot() >= level.slot())
                .take(levels)
                .enumerate()
            {
                let terms = problem
                    .objectives()
                    .objective(listed.objective())
                    .map_or(&[][..], |objective| objective.terms());
                read = read.saturating_add(terms.len() as u64);
                let mut value = 0_i128;
                for (column, cost) in terms {
                    if let Some(entry) = priced.get_mut(column.slot()) {
                        entry.push(PricedTerm {
                            level: at,
                            cost: *cost,
                        });
                    }
                    value = value.saturating_add(
                        i128::from(*cost)
                            .saturating_mul(x.get(column.slot()).copied().unwrap_or(0)),
                    );
                }
                values.push(value);
            }

            let users = vec![Vec::new(); reading.count()];

            Board {
                spec: BoardSpec { layout, priced },
                reading,
                rows: activity::Activity::new(layout),
                state: BoardState {
                    x,
                    users,
                    values,
                    trail: Vec::new(),
                    read,
                },
            }
        }

        // Every entry read, the shape's and the rows' included.
        pub(crate) fn read(&self) -> u64 {
            self.state
                .read
                .saturating_add(self.reading.read())
                .saturating_add(self.rows.read())
        }

        pub(crate) fn reading(&self) -> &reading::Reading<'l> {
            &self.reading
        }

        pub(crate) fn reading_mut(&mut self) -> &mut reading::Reading<'l> {
            &mut self.reading
        }

        // The point's value at the level, then at each later level read.
        pub(crate) fn values(&self) -> &[i128] {
            &self.state.values
        }

        pub(crate) fn value(&self, column: usize) -> i128 {
            self.state.x.get(column).copied().unwrap_or(0)
        }

        pub(crate) fn room(&self, column: usize) -> i128 {
            let (_, upper) = self.spec.layout.range(column);
            upper.saturating_sub(self.value(column)).max(0)
        }

        fn cost(&self, column: usize) -> i64 {
            self.spec
                .priced
                .get(column)
                .and_then(|listed| listed.first())
                .filter(|term| term.level == 0)
                .map_or(0, |term| term.cost)
        }

        // The point, its width read.
        pub(crate) fn point(&mut self) -> point::Point {
            self.state.read = self.state.read.saturating_add(self.state.x.len() as u64);

            point::Point::new(
                self.state
                    .x
                    .iter()
                    .map(|value| i64::try_from(*value).unwrap_or(0))
                    .collect(),
            )
        }

        // Each opening column's gated columns away from zero, read from every such column's rows.
        pub(crate) fn users(&mut self) {
            for column in 0..self.state.x.len() {
                if self.value(column) == 0 {
                    continue;
                }
                self.reading.load(column);
                for index in self.reading.gates(column) {
                    if let Some(users) = self.state.users.get_mut(*index) {
                        users.push(column);
                    }
                }
            }
        }

        // The open opening columns that may close, the least used first, the costliest on a tie, then
        // by index.
        pub(crate) fn order(&mut self) -> Vec<usize> {
            let mut order: Vec<(i128, i64, usize)> = Vec::new();
            for index in 0..self.state.users.len() {
                let Some(gate) = self.reading.gate(index) else {
                    continue;
                };
                if self.value(gate) < 1 || self.spec.layout.range(gate).0 >= 1 {
                    continue;
                }
                let users = self.state.users.get(index).map_or(&[][..], Vec::as_slice);
                self.state.read = self.state.read.saturating_add(users.len() as u64 + 1);
                let used = users
                    .iter()
                    .map(|column| self.value(*column))
                    .fold(0_i128, i128::saturating_add);
                order.push((used, -self.cost(gate), index));
            }
            order.sort_unstable();

            order.into_iter().map(|(_, _, index)| index).collect()
        }

        // The opening column's gated columns away from zero, by column.
        pub(crate) fn gated(&self, index: usize) -> Vec<usize> {
            let mut gated = self.state.users.get(index).cloned().unwrap_or_default();
            gated.sort_unstable();

            gated
        }

        // The rows the column lies in, read.
        pub(crate) fn rows_of(&mut self, column: usize) -> Vec<(usize, i64)> {
            let rows = self.spec.layout.rows_of(column);
            self.state.read = self.state.read.saturating_add(rows.len() as u64);

            rows.to_vec()
        }

        // The columns of the row other than `column` with the coefficient `a` and room in their box,
        // whose opening columns are all open and none is the one closing, the cheapest at the level
        // first; the row and every such column's gates read.
        pub(crate) fn options(
            &mut self,
            row: usize,
            column: usize,
            a: i64,
            closing: usize,
        ) -> Vec<usize> {
            let layout = self.spec.layout;
            let members = layout.terms(row);
            self.state.read = self.state.read.saturating_add(members.len() as u64);
            let mut options: Vec<(i64, usize)> = Vec::new();
            for (other, coefficient) in members {
                let other = other.slot();
                if other == column || *coefficient != a || self.room(other) <= 0 {
                    continue;
                }
                if self.routable(other, closing) {
                    options.push((self.cost(other), other));
                }
            }
            options.sort_unstable();

            options.into_iter().map(|(_, other)| other).collect()
        }

        fn routable(&mut self, column: usize, closing: usize) -> bool {
            self.reading.load(column);
            let listed = self.reading.gates(column);
            self.state.read = self.state.read.saturating_add(listed.len() as u64);

            listed.iter().all(|index| {
                *index != closing
                    && self
                        .reading
                        .gate(*index)
                        .and_then(|gate| self.state.x.get(gate))
                        .is_some_and(|value| *value >= 1)
            })
        }

        // Whether the change keeps every box, every indicator record a raise from zero meets, and
        // every row it moves within its range.
        pub(crate) fn fits(&mut self, change: &[(usize, i128)]) -> bool {
            self.rows.fits(change, &self.state.x)
        }

        pub(crate) fn apply(&mut self, change: &[(usize, i128)]) {
            for (column, next) in change {
                let was = self.value(*column);
                if was == *next {
                    continue;
                }
                self.state.trail.push(TrailEntry {
                    column: *column,
                    previous: was,
                });
                self.place(*column, *next);
            }
        }

        // Where the trail stands, to take back to.
        pub(crate) fn mark(&self) -> usize {
            self.state.trail.len()
        }

        pub(crate) fn undo(&mut self, mark: usize) {
            while self.state.trail.len() > mark {
                let Some(entry) = self.state.trail.pop() else {
                    break;
                };
                self.place(entry.column, entry.previous);
            }
        }

        fn place(&mut self, column: usize, next: i128) {
            let was = self.value(column);
            let by = next.saturating_sub(was);
            if let Some(entry) = self.state.x.get_mut(column) {
                *entry = next;
            }
            self.rows.shift(column, by);
            if let Some(listed) = self.spec.priced.get(column) {
                for term in listed {
                    if let Some(value) = self.state.values.get_mut(term.level) {
                        *value = value.saturating_add(i128::from(term.cost).saturating_mul(by));
                    }
                }
            }
            if (was == 0) != (next == 0) {
                self.reading.load(column);
                for index in self.reading.gates(column) {
                    if let Some(users) = self.state.users.get_mut(*index) {
                        match next == 0 {
                            true => users.retain(|user| *user != column),
                            false => users.push(column),
                        }
                    }
                }
            }
        }
    }

    pub(crate) mod activity {
        use crate::heur::improvement;

        // The rows' activities at the drop move's point, each read from its terms the first time a change
        // moves the row, and whether a change keeps every box, every indicator record a raise from zero
        // meets and every row it moves within its range; a move towards a row's open side does not read
        // it. Every entry it reads is counted.
        #[derive(Clone, Debug)]
        pub(crate) struct Activity<'l> {
            layout: &'l improvement::Layout,
            activity: Vec<Option<i128>>,
            scratch: Vec<(usize, i128)>,
            read: u64,
        }

        impl<'l> Activity<'l> {
            pub(crate) fn new(layout: &'l improvement::Layout) -> Activity<'l> {
                Activity {
                    layout,
                    activity: vec![None; layout.height()],
                    scratch: Vec::new(),
                    read: 0,
                }
            }

            pub(crate) fn read(&self) -> u64 {
                self.read
            }

            // The column moved by `by`: every row read so far follows it.
            pub(crate) fn shift(&mut self, column: usize, by: i128) {
                let layout = self.layout;
                let rows = layout.rows_of(column);
                self.read = self.read.saturating_add(rows.len() as u64);
                for (row, a) in rows {
                    if let Some(Some(activity)) = self.activity.get_mut(*row) {
                        *activity = activity.saturating_add(i128::from(*a).saturating_mul(by));
                    }
                }
            }

            // Whether the change, from the point `x`, keeps every box, record and row it moves.
            pub(crate) fn fits(&mut self, change: &[(usize, i128)], x: &[i128]) -> bool {
                let mut moved = std::mem::take(&mut self.scratch);
                moved.clear();
                let fits = self.within(change, x, &mut moved);
                self.scratch = moved;

                fits
            }

            fn within(
                &mut self,
                change: &[(usize, i128)],
                x: &[i128],
                moved: &mut Vec<(usize, i128)>,
            ) -> bool {
                let layout = self.layout;
                let value = |column: usize| x.get(column).copied().unwrap_or(0);
                for (column, next) in change {
                    let was = value(*column);
                    if *next == was {
                        continue;
                    }
                    let (lower, upper) = layout.range(*column);
                    if *next < lower || *next > upper {
                        return false;
                    }
                    // A record whose literal is the column itself reads the column's new value.
                    let at = |other: usize| match other == *column {
                        true => *next,
                        false => value(other),
                    };
                    if was == 0 && *next != 0 {
                        let literals = layout.forced_by(*column);
                        self.read = self.read.saturating_add(literals.len() as u64);
                        if literals.iter().any(|literal| at(*literal) >= 1) {
                            return false;
                        }
                    }
                    if was < 1 && *next >= 1 {
                        let forced = layout.forces(*column);
                        self.read = self.read.saturating_add(forced.len() as u64);
                        if forced.iter().any(|other| at(*other) != 0) {
                            return false;
                        }
                    }
                    let rows = layout.rows_of(*column);
                    self.read = self.read.saturating_add(rows.len() as u64);
                    moved.extend(rows.iter().map(|(row, a)| {
                        (
                            *row,
                            i128::from(*a).saturating_mul(next.saturating_sub(was)),
                        )
                    }));
                }
                moved.sort_unstable_by_key(|(row, _)| *row);
                let mut at = 0;
                while let Some((row, _)) = moved.get(at).copied() {
                    let mut by = 0_i128;
                    while let Some((next, step)) = moved.get(at).copied() {
                        if next != row {
                            break;
                        }
                        by = by.saturating_add(step);
                        at += 1;
                    }
                    let (lower, upper) = layout.side(row);
                    let relaxes = (by < 0 && lower <= -improvement::Layout::OPEN)
                        || (by > 0 && upper >= improvement::Layout::OPEN);
                    if by == 0 || relaxes {
                        continue;
                    }
                    let activity = self.activity(row, x).saturating_add(by);
                    if activity < lower || activity > upper {
                        return false;
                    }
                }

                true
            }

            // The row's activity at the point, read from its terms the first time.
            fn activity(&mut self, row: usize, x: &[i128]) -> i128 {
                if let Some(Some(activity)) = self.activity.get(row) {
                    return *activity;
                }
                let terms = self.layout.terms(row);
                self.read = self.read.saturating_add(terms.len() as u64);
                let activity = terms
                    .iter()
                    .map(|(column, a)| {
                        i128::from(*a).saturating_mul(x.get(column.slot()).copied().unwrap_or(0))
                    })
                    .fold(0_i128, i128::saturating_add);
                if let Some(entry) = self.activity.get_mut(row) {
                    *entry = Some(activity);
                }

                activity
            }
        }
    }
}

use std::sync::Arc;

use milp_core::lp::structure::opening;
use milp_core::model::{column, level};
use milp_core::space::point;

use crate::heur::candidate;
use crate::heur::improvement::{self, place};

/// Opener-drop local improvement pass over a feasible start point and shared layout.
///
/// Closes active opening columns (least-used first, costliest on ties) after emptying or
/// rerouting their gated columns across cover rows of at most `dense` terms. Lazily reads row
/// activities and column gate lists only when touched and checks `limit` before each candidate
/// drop so smaller limits replay identical prefixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OpenDrop {
    /// Entry-read cap checked before each drop attempt.
    pub limit: u64,
    /// Maximum number of nonzero terms allowed for a row to qualify as a rerouting cover row.
    pub dense: u64,
    /// Objective acceptance policy determining whether a drop is kept.
    pub keep: Keep,
}

/// Termination reason returned in [`Ran::ended`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ended {
    /// Completed a full round without keeping any improving drop.
    Settled,
    /// Stopped because the entry-read limit was reached before another drop could be tried.
    Capped,
}

/// Objective acceptance policy for keeping a candidate drop move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Keep {
    /// Compare only the current level's objective value.
    Own,
    /// Compare the current level and then every subsequent level lexicographically.
    Lexicographic,
}

/// Result of running [`OpenDrop::run`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ran {
    candidate: Option<candidate::Candidate>,
    touched: u64,
    tried: u64,
    drops: Vec<column::Id>,
    ended: Ended,
}

impl Ran {
    /// Returns the improved candidate point if the level objective strictly improved.
    pub fn candidate(&self) -> Option<&candidate::Candidate> {
        self.candidate.as_ref()
    }

    /// Consumes this result and returns the improved candidate point, if any.
    pub fn take(self) -> Option<candidate::Candidate> {
        self.candidate
    }

    /// Returns total entries read during the run.
    pub fn touched(&self) -> u64 {
        self.touched
    }

    /// Returns the number of opener-drop moves attempted.
    pub fn tried(&self) -> u64 {
        self.tried
    }

    /// Returns the opening columns dropped and kept, in application order.
    pub fn drops(&self) -> &[column::Id] {
        &self.drops
    }

    /// Returns whether the pass settled or stopped at its read limit.
    pub fn ended(&self) -> Ended {
        self.ended
    }

    pub(crate) fn new(
        candidate: Option<candidate::Candidate>,
        touched: u64,
        tried: u64,
        drops: Vec<column::Id>,
        ended: Ended,
    ) -> Ran {
        Ran {
            candidate,
            touched,
            tried,
            drops,
            ended,
        }
    }
}

impl OpenDrop {
    // A column is emptied in at most this many moves before its drop is given up.
    const MOVES: usize = 64;

    /// Returns whether `start` satisfies every bound, row range, limit, and indicator record in
    /// `layout`, paired with the number of entries read to verify it.
    pub fn admits(layout: &Arc<improvement::Layout>, start: &point::Point) -> (bool, u64) {
        let read = u64::try_from(layout.entries()).unwrap_or(u64::MAX);

        (place::Place::new(Arc::clone(layout), start).is_some(), read)
    }

    /// Runs opener-drop rounds from `start` over `layout` and `openers` priced at `level`.
    pub fn run(
        &self,
        layout: &improvement::Layout,
        level: level::Id,
        openers: &opening::Openers,
        start: &point::Point,
    ) -> Ran {
        let width = layout.width();
        let Some(x) = (0..width)
            .map(|slot| start.values().get(slot).copied().map(i128::from))
            .collect::<Option<Vec<i128>>>()
        else {
            return Ran::new(None, 0, 0, Vec::new(), Ended::Settled);
        };
        let mut board = board::Board::new(
            layout,
            reading::Reading::new(layout, openers, self.dense),
            x,
            level,
            self.keep,
        );
        board.users();
        let start = board.values().to_vec();
        let mut best = start.clone();
        let mut tried = 0_u64;
        let mut drops = Vec::new();
        let mut ended = Ended::Settled;
        'rounds: loop {
            let order = board.order();
            let mut kept = false;
            for index in order {
                if board.read() >= self.limit {
                    ended = Ended::Capped;
                    break 'rounds;
                }
                // A gate a drop earlier this round closed is no longer open.
                let Some(gate) = board
                    .reading()
                    .gate(index)
                    .filter(|gate| board.value(*gate) >= 1)
                else {
                    continue;
                };
                tried = tried.saturating_add(1);
                let mark = board.mark();
                if !self.drop(&mut board, index) {
                    continue;
                }
                if board.values() < best.as_slice() {
                    best = board.values().to_vec();
                    drops.push(column::Id::new(u32::try_from(gate).unwrap_or(u32::MAX)));
                    kept = true;
                    continue;
                }
                board.undo(mark);
            }
            if !kept {
                break;
            }
        }
        // A drop not kept was taken back, so the point stands at the best kept.
        let candidate =
            (best.first() < start.first()).then(|| candidate::Candidate::Complete(board.point()));

        Ran::new(candidate, board.read(), tried, drops, ended)
    }

    // The opening column's gated columns emptied and it closed; false, with nothing changed, when
    // some column could not be emptied or the close leaves a row's range.
    fn drop(&self, board: &mut board::Board<'_>, index: usize) -> bool {
        let mark = board.mark();
        let Some(gate) = board.reading().gate(index) else {
            return false;
        };
        for column in board.gated(index) {
            let mut moves = 0;
            while board.value(column) > 0 {
                moves += 1;
                if moves > OpenDrop::MOVES {
                    board.undo(mark);
                    return false;
                }
                let lowered = [(column, 0)];
                if board.fits(&lowered) {
                    board.apply(&lowered);
                    break;
                }
                if !self.reroute(board, column, index) {
                    board.undo(mark);
                    return false;
                }
            }
        }
        let closing = [(gate, 0)];
        if !board.fits(&closing) {
            board.undo(mark);
            return false;
        }
        board.apply(&closing);

        true
    }

    // Some of the column's units moved, within the first cover row it lies in that has room, to
    // the cheapest other column of that row with the same coefficient whose gates stay open
    // without the one closing; false when no such move fits.
    fn reroute(&self, board: &mut board::Board<'_>, column: usize, closing: usize) -> bool {
        for (row, a) in board.rows_of(column) {
            if !board.reading_mut().is_cover(row) {
                continue;
            }
            for other in board.options(row, column, a, closing) {
                let units = board.value(column).min(board.room(other));
                let change = [
                    (column, board.value(column).saturating_sub(units)),
                    (other, board.value(other).saturating_add(units)),
                ];
                if board.fits(&change) {
                    board.apply(&change);
                    return true;
                }
            }
        }

        false
    }
}

pub(crate) mod reading {
    use milp_core::lp::structure::opening;

    use crate::heur::improvement;

    // What the drop move reads of the problem's shape, apart from any point, each part on its first
    // ask, decomposed into immutable spec, lazy caches, and read counter.
    #[derive(Clone, Debug)]
    pub(crate) struct Reading<'l> {
        spec: ReadingSpec<'l>,
        cache: ReadingCache,
        read: u64,
    }

    #[derive(Clone, Debug)]
    struct ReadingSpec<'l> {
        layout: &'l improvement::Layout,
        openers: &'l opening::Openers,
        dense: u64,
        columns: Vec<usize>,
        opener: Vec<Option<u32>>,
    }

    #[derive(Clone, Debug)]
    struct ReadingCache {
        listed: Vec<Option<Vec<usize>>>,
        gate: Vec<Option<Option<u32>>>,
        cover: Vec<Option<bool>>,
        gates: Vec<Option<u32>>,
        loaded: Vec<Vec<usize>>,
    }

    impl<'l> Reading<'l> {
        pub(crate) fn new(
            layout: &'l improvement::Layout,
            openers: &'l opening::Openers,
            dense: u64,
        ) -> Reading<'l> {
            let width = layout.width();
            let height = layout.height();
            let columns: Vec<usize> = openers
                .openers()
                .iter()
                .map(|opener| opener.column().slot())
                .collect();
            let opener = columns.iter().enumerate().fold(
                vec![None; width],
                |mut opener: Vec<Option<u32>>, (index, column)| {
                    if let Some(entry) = opener.get_mut(*column) {
                        *entry = u32::try_from(index).ok();
                    }
                    opener
                },
            );
            let read = columns.len() as u64;
            let count = columns.len();

            Reading {
                spec: ReadingSpec {
                    layout,
                    openers,
                    dense,
                    columns,
                    opener,
                },
                cache: ReadingCache {
                    listed: vec![None; count],
                    gate: vec![None; height],
                    cover: vec![None; height],
                    gates: vec![None; width],
                    loaded: Vec::new(),
                },
                read,
            }
        }

        pub(crate) fn read(&self) -> u64 {
            self.read
        }

        pub(crate) fn count(&self) -> usize {
            self.spec.columns.len()
        }

        // The opening column's own column.
        pub(crate) fn gate(&self, index: usize) -> Option<usize> {
            self.spec.columns.get(index).copied()
        }

        // The opening columns gating the column, once `load` read them.
        pub(crate) fn gates(&self, column: usize) -> &[usize] {
            self.cache
                .gates
                .get(column)
                .copied()
                .flatten()
                .and_then(|at| self.cache.loaded.get(usize::try_from(at).ok()?))
                .map_or(&[], Vec::as_slice)
        }

        // Reads the opening columns gating the column, from the rows it lies in with a positive
        // coefficient, unless already read; its own opening column is left out.
        pub(crate) fn load(&mut self, column: usize) {
            if !self.cache.gates.get(column).is_some_and(Option::is_none) {
                return;
            }
            let layout = self.spec.layout;
            let rows = layout.rows_of(column);
            self.read = self.read.saturating_add(rows.len() as u64);
            let mut found: Vec<usize> = rows
                .iter()
                .filter(|(_, a)| *a > 0)
                .filter_map(|(row, _)| self.gated_by(*row))
                .collect();
            found.retain(|index| self.spec.columns.get(*index) != Some(&column));
            found.sort_unstable();
            found.dedup();
            if let Some(entry) = self.cache.gates.get_mut(column) {
                *entry = u32::try_from(self.cache.loaded.len()).ok();
                self.cache.loaded.push(found);
            }
        }

        // The opening column the row gates on, if any.
        pub(crate) fn gated_by(&mut self, row: usize) -> Option<usize> {
            if let Some(Some(known)) = self.cache.gate.get(row) {
                return known.and_then(|index| usize::try_from(index).ok());
            }
            let layout = self.spec.layout;
            let (lower, upper) = layout.side(row);
            let mut found = None;
            if upper <= 0 && lower <= -improvement::Layout::OPEN {
                let terms = layout.terms(row);
                self.read = self.read.saturating_add(terms.len() as u64);
                let mut negative = terms.iter().filter(|(_, a)| *a < 0);
                if let (Some((column, _)), None) = (negative.next(), negative.next())
                    && let Some(index) = self.spec.opener.get(column.slot()).copied().flatten()
                    && let Ok(at) = usize::try_from(index)
                    && self.lists(at, row)
                {
                    found = Some(index);
                }
            }
            if let Some(entry) = self.cache.gate.get_mut(row) {
                *entry = Some(found);
            }

            found.and_then(|index| usize::try_from(index).ok())
        }

        // Whether the opening column lists the row, its rows read on the first ask.
        fn lists(&mut self, index: usize, row: usize) -> bool {
            if self.cache.listed.get(index).is_some_and(Option::is_none) {
                let mut rows: Vec<usize> = self
                    .spec
                    .openers
                    .openers()
                    .get(index)
                    .map_or_else(Vec::new, |opener| {
                        opener.rows().iter().map(|(row, _)| row.slot()).collect()
                    });
                self.read = self.read.saturating_add(rows.len() as u64);
                rows.sort_unstable();
                if let Some(entry) = self.cache.listed.get_mut(index) {
                    *entry = Some(rows);
                }
            }

            self.cache
                .listed
                .get(index)
                .and_then(Option::as_ref)
                .is_some_and(|rows| rows.binary_search(&row).is_ok())
        }

        pub(crate) fn is_cover(&mut self, row: usize) -> bool {
            if let Some(Some(cover)) = self.cache.cover.get(row) {
                return *cover;
            }
            let layout = self.spec.layout;
            let terms = layout.terms(row);
            let (lower, _) = layout.side(row);
            let cover = terms.len() as u64 <= self.spec.dense
                && lower > 0
                && self.gated_by(row).is_none()
                && {
                    self.read = self.read.saturating_add(terms.len() as u64);
                    terms.iter().all(|(_, a)| *a > 0)
                };
            if let Some(entry) = self.cache.cover.get_mut(row) {
                *entry = Some(cover);
            }

            cover
        }
    }
}
