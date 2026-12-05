//! Read the rows once before the column stage builds its working problem and its views, and send the stage back unchanged where no active column pass could take anything, because on most problems the passes find nothing and their views cost several readings of the rows.

pub(crate) mod table {
    //! Store column screen tables, cost comparisons, per-column read summaries, and tuple hashing together, because the screen evaluates every column pass from these compact flat tables.

    // Per slot, its entries in the order they were given, all in one list.
    #[derive(Clone, Debug)]
    pub(crate) struct Table {
        starts: Vec<usize>,
        entries: Vec<(u32, i64)>,
    }

    impl Table {
        // The table of `width` slots from each entry with its slot; an entry past the width is left
        // out.
        pub(crate) fn new(width: usize, given: &[(usize, (u32, i64))]) -> Table {
            let mut counts = vec![0_usize; width];
            for (slot, _) in given {
                if let Some(count) = counts.get_mut(*slot) {
                    *count = count.saturating_add(1);
                }
            }
            let mut starts = Vec::with_capacity(width.saturating_add(1));
            let mut total = 0_usize;
            for count in &counts {
                starts.push(total);
                total = total.saturating_add(*count);
            }
            starts.push(total);
            let mut entries = vec![(0_u32, 0_i64); total];
            let mut next = starts.clone();
            for (slot, entry) in given {
                let Some(at) = next.get_mut(*slot) else {
                    continue;
                };
                if let Some(place) = entries.get_mut(*at) {
                    *place = *entry;
                }
                *at = at.saturating_add(1);
            }

            Table { starts, entries }
        }

        // The table of each row's terms by column slot, in row order: rows come in order, so each
        // is laid out where the one before it ended, with no list of entries to sort them from.
        pub(crate) fn rows(rows: impl Iterator<Item = impl Iterator<Item = (u32, i64)>>) -> Table {
            let mut starts = vec![0_usize];
            let mut entries: Vec<(u32, i64)> = Vec::new();
            for terms in rows {
                entries.extend(terms);
                starts.push(entries.len());
            }

            Table { starts, entries }
        }

        // The table read the other way, over `width` slots: each slot's entries are the table's
        // slots that hold it, with the value there, in slot order, as `new` lays out a list given
        // in that order.
        pub(crate) fn transposed(&self, width: usize) -> Table {
            let mut counts = vec![0_usize; width];
            for (slot, _) in &self.entries {
                if let Some(count) = usize::try_from(*slot)
                    .ok()
                    .and_then(|at| counts.get_mut(at))
                {
                    *count = count.saturating_add(1);
                }
            }
            let mut starts = Vec::with_capacity(width.saturating_add(1));
            let mut total = 0_usize;
            for count in &counts {
                starts.push(total);
                total = total.saturating_add(*count);
            }
            starts.push(total);
            let mut entries = vec![(0_u32, 0_i64); total];
            let mut next = starts.clone();
            for (row, pair) in (0_u32..).zip(self.starts.windows(2)) {
                let [from, to] = pair else {
                    continue;
                };
                for (slot, value) in self.entries.get(*from..*to).unwrap_or_default() {
                    let Some(at) = usize::try_from(*slot).ok().and_then(|at| next.get_mut(at))
                    else {
                        continue;
                    };
                    if let Some(place) = entries.get_mut(*at) {
                        *place = (row, *value);
                    }
                    *at = at.saturating_add(1);
                }
            }

            Table { starts, entries }
        }

        // The slot's entries; none for a slot past the width.
        pub(crate) fn of(&self, slot: usize) -> &[(u32, i64)] {
            match (
                self.starts.get(slot),
                self.starts.get(slot.saturating_add(1)),
            ) {
                (Some(from), Some(to)) => self.entries.get(*from..*to).unwrap_or_default(),
                _ => &[],
            }
        }

        // The table with each slot's entries sorted.
        pub(crate) fn sorted(mut self) -> Table {
            for pair in self.starts.windows(2) {
                if let [from, to] = pair
                    && let Some(listed) = self.entries.get_mut(*from..*to)
                {
                    listed.sort_unstable();
                }
            }

            self
        }
    }

    pub(crate) mod costs {
        // A column's costs, each objective's slot with the column's cost in it, in objective order.
        pub(crate) struct Costs;

        impl Costs {
            // Whether the first costs no more than the second in every objective, a cost missing from a
            // list being 0, as the dominated pass reads them.
            pub(crate) fn cheaper(ours: &[(u32, i64)], theirs: &[(u32, i64)]) -> bool {
                let (mut left, mut right) = (ours.iter().peekable(), theirs.iter().peekable());
                loop {
                    let (c_ours, c_theirs) = match (left.peek(), right.peek()) {
                        (None, None) => return true,
                        (Some((_, c)), None) => {
                            let c = *c;
                            left.next();
                            (c, 0)
                        }
                        (None, Some((_, c))) => {
                            let c = *c;
                            right.next();
                            (0, c)
                        }
                        (Some((one, a)), Some((other, b))) => match one.cmp(other) {
                            std::cmp::Ordering::Less => {
                                let a = *a;
                                left.next();
                                (a, 0)
                            }
                            std::cmp::Ordering::Greater => {
                                let b = *b;
                                right.next();
                                (0, b)
                            }
                            std::cmp::Ordering::Equal => {
                                let (a, b) = (*a, *b);
                                left.next();
                                right.next();
                                (a, b)
                            }
                        },
                    };
                    if c_ours > c_theirs {
                        return false;
                    }
                }
            }
        }
    }

    pub(crate) mod read {
        // A column as the screen read it: its slot, its key's hash, whether the dominated pass may hold
        // it at its bound and whether some row it is in bounds it as a dominator.
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct Read {
            pub(crate) slot: u32,
            pub(crate) key: u64,
            pub(crate) loser: bool,
            pub(crate) winner: bool,
        }
    }

    pub(crate) mod tuples {
        // The tuples a column pass builds for a column, its key or its signature.
        pub(crate) struct Tuples;

        impl Tuples {
            // A fixed mix of the sorted tuples, so equal lists give equal hashes.
            pub(crate) fn hash(tuples: &[(u8, u32, i64)]) -> u64 {
                tuples
                    .iter()
                    .fold(0x9e37_79b9_7f4a_7c15_u64, |h, (tag, id, a)| {
                        let word = (u64::from(*tag) << 32) | u64::from(*id);
                        Tuples::mix(Tuples::mix(h ^ word) ^ u64::from_le_bytes(a.to_le_bytes()))
                    })
            }

            // The finaliser of a 64-bit mixing function, for spreading equal-length words.
            fn mix(mut z: u64) -> u64 {
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
        }
    }
}

use std::collections::BTreeSet;

use milp_simplex::column;

use crate::control::{job, tally};
use crate::model::column as core_column;
use crate::model::problem;
use crate::presolve::pass::gate;
use crate::presolve::protected::guard;
use crate::presolve::screen::table::{costs, read, tuples};
use crate::presolve::view::bearing;
use crate::presolve::working::canonical;
use crate::presolve::working::row::{open, span};
use crate::presolve::{clique, protected, settings, working};

// What the passes would see at the stage's start, read straight from the problem with no copy of
// its rows: each row's bearing, and for each column the key the dominated pass compares within
// and the signature the parallel pass merges by, each as a hash of the very tuples the pass
// builds, sorted as it sorts them. Two columns the dominated pass compares have one key, so one
// hash; two the parallel pass merges have one signature, so one hash. When `DualFix::On` is
// enabled, `Screen::run` also checks `dual_candidate` for each eligible column and returns
// `Verdict::Maybe` as soon as any column has zero locks in a cost-compatible direction. The
// screen says `Nothing` only where no active dual-fix candidate exists, no two parallel
// candidates share a signature hash, and no two dominance candidates of one key hash pass the
// pass's first test, the costs in every objective, with the loser at its bound in the tie order
// and the winner one some row it is in bounds; every other problem goes to the passes. A hash
// two different keys share only sends a problem on.
pub(crate) struct Screen;

// Whether the column passes may take something, or the screen was stopped by the room its
// caller gave it before it could say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Nothing,
    Maybe,
    Stopped,
}

impl Screen {
    const ROW: u8 = 0;
    const GATE: u8 = 1;
    const COST: u8 = 2;
    const TIE: u8 = 3;

    // The verdict, with the entries read, the pairs of columns compared and, steering nothing,
    // the entries copied into the row and column tables and the tuples and gates sorted and
    // hashed; stopped once the pairs compared reach `room`, where given, or where a check of the
    // limit `pace` meters for stops it.
    pub(crate) fn run(
        problem: &problem::MipProblem,
        protected: &protected::Protected,
        dual_fix: settings::DualFix,
        room: Option<u64>,
        pace: &mut job::Pace,
    ) -> (Verdict, u64, u64, u64) {
        let boxes: Vec<column::Bounds> = problem
            .columns()
            .iter()
            .map(|(_, listed)| listed.bounds())
            .collect();
        let opens = open::Open::read(problem);
        let kinds: Vec<core_column::Integrality> = problem
            .columns()
            .iter()
            .map(|(_, listed)| listed.integrality())
            .collect();
        let integer: Vec<bool> = kinds
            .iter()
            .map(|kind| *kind == core_column::Integrality::Integer)
            .collect();
        let width = boxes.len();
        let mut read = 0_u64;

        // Each row's terms by slot, its sides and guard, and its bearing; and each column's rows
        // with its coefficient there, in row order.
        let rows = table::Table::rows(
            problem
                .rows()
                .iter()
                .map(|(_, listed)| listed.terms().iter().map(|(column, a)| (column.get(), *a))),
        );
        let height = problem.rows().len();
        let mut sides: Vec<(Option<i128>, Option<i128>)> = Vec::with_capacity(height);
        let mut guards: Vec<guard::Guard> = Vec::with_capacity(height);
        let mut bearings: Vec<bearing::Bearing> = Vec::with_capacity(height);
        let check_clean_activity = !problem.boxed() || dual_fix == settings::DualFix::On;
        let mut clean_activity_maybe = false;
        let mut live_rows = 0_usize;
        let mut live_nonzeros = 0_u64;
        let mut unit_span_rows = 0_usize;
        let mut eq2_count = 0_usize;
        let max_parallel_rows = clique::MAX_STAGE_ROWS.saturating_mul(2);
        let mut seen_parallel: BTreeSet<u64> = BTreeSet::new();
        let mut parallel_row_maybe = false;
        for (row, (id, listed)) in problem.rows().iter().enumerate() {
            let terms = rows.of(row);
            let (lower, upper) = working::Working::sides(listed.range());
            let held = protected.row(id.slot());
            if held != guard::Guard::Aside {
                live_rows = live_rows.saturating_add(1);
                live_nonzeros =
                    live_nonzeros.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                if dual_fix == settings::DualFix::On
                    && held == guard::Guard::Open
                    && terms.len() >= 2
                {
                    if lower.is_some() && lower == upper && width <= clique::MAX_PROBLEM_COLS {
                        let mut live_terms = 0_usize;
                        for &(col, a) in terms {
                            if a == 0 {
                                continue;
                            }
                            let Ok(slot) = usize::try_from(col) else {
                                continue;
                            };
                            let settled = !open::Open::at(&opens, slot).any()
                                && boxes.get(slot).is_some_and(|b| b.lower() == b.upper());
                            if !settled {
                                live_terms = live_terms.saturating_add(1);
                                if live_terms > 2 {
                                    break;
                                }
                            }
                        }
                        if live_terms == 2 {
                            eq2_count = eq2_count.saturating_add(1);
                        }
                    }
                    if !parallel_row_maybe
                        && live_rows <= max_parallel_rows
                        && let Some(canon) = canonical::Canonical::canonicalize(
                            terms, lower, upper, &boxes, &opens, &kinds,
                        )
                        && !seen_parallel.insert(canonical::Canonical::hash_key(&canon.key))
                    {
                        parallel_row_maybe = true;
                    }
                }
                if dual_fix == settings::DualFix::On && unit_span_rows < 2 {
                    let mut unit_cols = 0_usize;
                    for &(col, a) in terms {
                        if a == 0 {
                            continue;
                        }
                        if let Ok(slot) = usize::try_from(col)
                            && integer.get(slot) == Some(&true)
                            && !open::Open::at(&opens, slot).any()
                            && boxes
                                .get(slot)
                                .is_some_and(|b| b.upper().checked_sub(b.lower()) == Some(1))
                        {
                            unit_cols = unit_cols.saturating_add(1);
                            if unit_cols >= 2 {
                                unit_span_rows = unit_span_rows.saturating_add(1);
                                break;
                            }
                        }
                    }
                }
            }
            bearings.push(bearing::Bearing::of(
                terms,
                (lower, upper),
                held,
                &boxes,
                &opens,
            ));
            sides.push((lower, upper));
            guards.push(held);
            if check_clean_activity
                && !clean_activity_maybe
                && held != guard::Guard::Aside
                && let Some(row_span) = span::Span::over(terms, &boxes, &opens)
            {
                let active_clean = held == guard::Guard::Open
                    && (row_span.misses(lower, upper)
                        || row_span.within(lower, upper)
                        || matches!((lower, upper), (Some(lo), Some(hi)) if lo < hi && ((row_span.open().0 == 0 && row_span.least() >= lo) || (row_span.open().1 == 0 && row_span.most() <= hi))));
                if active_clean || row_span.narrows(lower, upper) {
                    clean_activity_maybe = true;
                }
            }
            let entries = u64::try_from(terms.len()).unwrap_or(u64::MAX);
            read = read.saturating_add(entries);
            let step = tally::Tally::read(entries).add(tally::Tally::apart(tally::Apart::screen(
                entries.saturating_mul(2),
            )));
            if pace.step(step, entries) != job::Verdict::Go {
                return (Verdict::Stopped, read, 0, read.saturating_mul(2));
            }
        }
        if clean_activity_maybe
            || (eq2_count > 0 && width <= clique::MAX_PROBLEM_COLS)
            || (parallel_row_maybe && live_rows <= max_parallel_rows)
        {
            return (Verdict::Maybe, read, 0, read.saturating_mul(2));
        }
        let columns = rows.transposed(width);
        let mut hashed = read.saturating_mul(2);
        let mut paced = hashed;
        let row_of = |row: u32| rows.of(usize::try_from(row).unwrap_or(usize::MAX));
        let rows_of = |column: u32| columns.of(usize::try_from(column).unwrap_or(usize::MAX));

        // Each column's costs in objective order and its tie entries in coordinate order, read
        // whole and metered once read, as every other reading here is.
        let rows_read = read;
        let mut given: Vec<(usize, (u32, i64))> = Vec::new();
        for (objective, listed) in (0_u32..).zip(problem.objectives().objectives()) {
            read = read.saturating_add(u64::try_from(listed.terms().len()).unwrap_or(u64::MAX));
            given.extend(
                listed
                    .terms()
                    .iter()
                    .map(|(column, c)| (column.slot(), (objective, *c))),
            );
        }
        let costs = table::Table::new(width, &given);
        given.clear();
        for entry in problem.tie().entries() {
            read = read.saturating_add(1);
            given.push((
                entry.column().slot(),
                (entry.coordinate().get(), entry.scale()),
            ));
        }
        let ties = table::Table::new(width, &given).sorted();
        pace.meter(tally::Tally::read(read.saturating_sub(rows_read)));

        let held = |column: u32| {
            usize::try_from(column)
                .ok()
                .and_then(|slot| boxes.get(slot))
                .copied()
        };
        let whole = |column: u32| {
            usize::try_from(column)
                .ok()
                .and_then(|slot| integer.get(slot))
                .copied()
                .unwrap_or(false)
        };
        let free_of =
            |column: u32| open::Open::at(&opens, usize::try_from(column).unwrap_or(usize::MAX));
        // A finite-bounded column a pass may take: integer, not at one value, and protected by
        // nothing but the tie order. The passes also leave out a column a row or an objective names
        // twice; the screen reads it as a candidate, which only sends more problems on.
        let candidate = |column: u32| {
            !free_of(column).any()
                && held(column).is_some_and(|held| held.lower() < held.upper())
                && whole(column)
                && usize::try_from(column)
                    .is_ok_and(|slot| protected.column(slot) != guard::Guard::Kept)
        };

        let mut tuples: Vec<(u8, u32, i64)> = Vec::new();
        let mut gates: Vec<gate::Gate> = Vec::new();
        let mut sorted: Vec<gate::Gate> = Vec::new();
        let mut signed: Vec<(u64, u32)> = Vec::new();
        let mut keyed: Vec<read::Read> = Vec::new();
        for column in 0..u32::try_from(width).unwrap_or(0) {
            let free = free_of(column);
            if !candidate(column) {
                let dual_only = dual_fix == settings::DualFix::On
                    && !(free.lower && free.upper)
                    && held(column).is_some_and(|held| free.any() || held.lower() < held.upper())
                    && usize::try_from(column)
                        .is_ok_and(|slot| protected.column(slot) != guard::Guard::Kept);
                if !dual_only {
                    continue;
                }
                let own = rows_of(column);
                let at = usize::try_from(column).unwrap_or(usize::MAX);
                let cost = costs.of(at);
                let entries = u64::try_from(own.len())
                    .unwrap_or(u64::MAX)
                    .saturating_add(u64::try_from(cost.len()).unwrap_or(u64::MAX))
                    .max(1);
                read = read.saturating_add(entries);
                let step = tally::Tally::read(entries).add(tally::Tally::apart(
                    tally::Apart::screen(hashed.saturating_sub(paced)),
                ));
                paced = hashed;
                if pace.step(step, entries) != job::Verdict::Go {
                    return (Verdict::Stopped, read, 0, hashed);
                }
                if Screen::dual_candidate(own, cost, &sides, &guards, &bearings, free) {
                    return (Verdict::Maybe, read, 0, hashed);
                }
                continue;
            }
            let own = rows_of(column);
            let entries = u64::try_from(own.len()).unwrap_or(u64::MAX);
            read = read.saturating_add(entries);
            // The column's reading, with what the columns before it sorted and hashed.
            let step = tally::Tally::read(entries).add(tally::Tally::apart(tally::Apart::screen(
                hashed.saturating_sub(paced),
            )));
            paced = hashed;
            if pace.step(step, entries) != job::Verdict::Go {
                return (Verdict::Stopped, read, 0, hashed);
            }
            let at = usize::try_from(column).unwrap_or(usize::MAX);
            if dual_fix == settings::DualFix::On {
                let cost = costs.of(at);
                let extra = u64::try_from(cost.len())
                    .unwrap_or(u64::MAX)
                    .max(u64::from(entries == 0));
                read = read.saturating_add(extra);
                if pace.step(tally::Tally::read(extra), extra) != job::Verdict::Go {
                    return (Verdict::Stopped, read, 0, hashed);
                }
                if Screen::dual_candidate(own, cost, &sides, &guards, &bearings, free) {
                    return (Verdict::Maybe, read, 0, hashed);
                }
            }
            gates.clear();
            for (row, a) in own {
                let Some(found) = gate::Gate::at(
                    column,
                    (*row, *a),
                    (&bearings, &sides, &guards),
                    row_of(*row),
                    (&boxes, &opens, &integer),
                ) else {
                    continue;
                };
                gates.push(found);
            }
            let Some(own_box) = held(column) else {
                continue;
            };
            let cost = costs.of(at);
            let tie = ties.of(at);

            // The key, as the dominated pass builds it.
            tuples.clear();
            tuples.extend(gates.iter().map(|listed| (0, listed.gate, 0)));
            for (row, a) in own {
                let Some(found) = usize::try_from(*row).ok().and_then(|at| bearings.get(at)) else {
                    continue;
                };
                let binding = found.force == bearing::Force::Binding;
                let both = found.rising.is_some() && found.falling.is_some();
                let kept = usize::try_from(*row)
                    .ok()
                    .and_then(|at| guards.get(at))
                    .is_none_or(|listed| *listed == guard::Guard::Kept);
                let gated = gates.iter().any(|listed| listed.row == *row);
                match (binding, both, kept, gated) {
                    (true, true, _, _) => tuples.push((1, *row, *a)),
                    (true, false, false, false) if found.rising.is_some() && *a > 0 => {
                        tuples.push((2, *row, 0));
                    }
                    (true, false, false, false) if found.falling.is_some() && *a < 0 => {
                        tuples.push((2, *row, 0));
                    }
                    _ => {}
                }
            }
            tuples.sort_unstable();
            hashed = hashed.saturating_add(u64::try_from(tuples.len()).unwrap_or(u64::MAX));
            tuples.dedup();
            let key = tuples::Tuples::hash(&tuples);
            let loser = tie
                .iter()
                .all(|(_, scale)| own_box.lower() == 0 || *scale == 0);
            let winner = own.iter().any(|(row, a)| {
                let Some(found) = usize::try_from(*row).ok().and_then(|at| bearings.get(at)) else {
                    return false;
                };
                let room = match *a > 0 {
                    true => found.rising,
                    false => found.falling,
                };
                let width = i128::from(own_box.upper()) - i128::from(own_box.lower());
                found.force != bearing::Force::Slack
                    && *a != 0
                    && room.is_some_and(|room| {
                        room >= 0 && room / i128::from(a.unsigned_abs()) <= width
                    })
            });
            keyed.push(read::Read {
                slot: column,
                key,
                loser,
                winner,
            });

            // The signature, as the parallel pass builds it, for a column it may merge.
            sorted.clear();
            sorted.extend_from_slice(&gates);
            sorted.sort_unstable_by_key(|listed| listed.gate);
            hashed = hashed.saturating_add(u64::try_from(sorted.len()).unwrap_or(u64::MAX));
            let twice = sorted.windows(2).any(|pair| match pair {
                [one, other] => one.gate == other.gate,
                _ => false,
            });
            if own_box.lower() != 0 || tie.len() > 1 || twice {
                continue;
            }
            tuples.clear();
            tuples.extend(own.iter().map(|(row, a)| {
                match gates.iter().find(|listed| listed.row == *row) {
                    Some(listed) => (Screen::GATE, listed.gate, *a),
                    None => (Screen::ROW, *row, *a),
                }
            }));
            tuples.extend(
                cost.iter()
                    .map(|(objective, c)| (Screen::COST, *objective, *c)),
            );
            tuples.extend(tie.iter().map(|(_, scale)| (Screen::TIE, 0, *scale)));
            tuples.sort_unstable();
            hashed = hashed.saturating_add(u64::try_from(tuples.len()).unwrap_or(u64::MAX));
            signed.push((tuples::Tuples::hash(&tuples), column));
        }

        signed.sort_unstable();
        hashed = hashed.saturating_add(u64::try_from(signed.len()).unwrap_or(u64::MAX));
        // What the last column and the signatures' sort hashed, metered before the verdict.
        pace.meter(tally::Tally::apart(tally::Apart::screen(
            hashed.saturating_sub(paced),
        )));
        paced = hashed;
        if signed
            .windows(2)
            .any(|pair| matches!(pair, [(one, _), (other, _)] if one == other))
        {
            return (Verdict::Maybe, read, 0, hashed);
        }

        // Each column is read once, so the slot makes the order total and an unstable sort gives
        // the one order.
        keyed
            .sort_unstable_by(|one, other| one.key.cmp(&other.key).then(one.slot.cmp(&other.slot)));
        hashed = hashed.saturating_add(u64::try_from(keyed.len()).unwrap_or(u64::MAX));
        pace.meter(tally::Tally::apart(tally::Apart::screen(
            hashed.saturating_sub(paced),
        )));
        let mut compared = 0_u64;
        for class in keyed.chunk_by(|one, other| one.key == other.key) {
            if class.len() < 2 {
                continue;
            }
            for winner in class.iter().filter(|listed| listed.winner) {
                for loser in class.iter().filter(|listed| listed.loser) {
                    if winner.slot == loser.slot {
                        continue;
                    }
                    if room.is_some_and(|room| compared >= room)
                        || pace.step(tally::Tally::scan(1), 1) != job::Verdict::Go
                    {
                        return (Verdict::Stopped, read, compared, hashed);
                    }
                    compared = compared.saturating_add(1);
                    let ours = costs.of(usize::try_from(winner.slot).unwrap_or(usize::MAX));
                    let theirs = costs.of(usize::try_from(loser.slot).unwrap_or(usize::MAX));
                    if costs::Costs::cheaper(ours, theirs) {
                        return (Verdict::Maybe, read, compared, hashed);
                    }
                }
            }
        }

        if dual_fix == settings::DualFix::On
            && unit_span_rows >= 2
            && width <= clique::MAX_PROBLEM_COLS
            && live_rows <= clique::MAX_STAGE_ROWS
            && live_nonzeros <= clique::MAX_PROBLEM_NONZEROS
        {
            return (Verdict::Maybe, read, compared, hashed);
        }

        (Verdict::Nothing, read, compared, hashed)
    }

    // Whether the column has zero locks in at least one cost-compatible direction across all
    // binding rows (`Guard::Open` non-slack, `Guard::Kept` with an implicit upper side, and
    // `Guard::Aside`). A false positive only sends the problem on to `Stage::passes`; a false
    // negative is impossible because round 1 of `DualFix` checks a strictly stronger predicate.
    fn dual_candidate(
        own: &[(u32, i64)],
        cost: &[(u32, i64)],
        sides: &[(Option<i128>, Option<i128>)],
        guards: &[guard::Guard],
        bearings: &[bearing::Bearing],
        free: open::Open,
    ) -> bool {
        let mut up = 0_u32;
        let mut down = 0_u32;
        for &(row, a) in own {
            if a == 0 {
                continue;
            }
            let Ok(slot) = usize::try_from(row) else {
                continue;
            };
            let (Some(&(lower, upper)), Some(&guard), Some(bearing)) =
                (sides.get(slot), guards.get(slot), bearings.get(slot))
            else {
                continue;
            };
            if guard == guard::Guard::Open && bearing.force == bearing::Force::Slack {
                continue;
            }
            let rising = match guard {
                guard::Guard::Kept => true,
                guard::Guard::Open => {
                    upper.is_some() && bearing.upper_force == bearing::Force::Binding
                }
                guard::Guard::Aside | guard::Guard::Ranked => upper.is_some(),
            };
            let falling = match guard {
                guard::Guard::Open => {
                    lower.is_some() && bearing.lower_force == bearing::Force::Binding
                }
                guard::Guard::Kept | guard::Guard::Aside | guard::Guard::Ranked => lower.is_some(),
            };
            if a > 0 {
                up = up.saturating_add(u32::from(rising));
                down = down.saturating_add(u32::from(falling));
            } else {
                up = up.saturating_add(u32::from(falling));
                down = down.saturating_add(u32::from(rising));
            }
            if up > 0 && down > 0 {
                return false;
            }
        }
        let mut all_nonneg = true;
        let mut all_nonpos = true;
        for &(_, c) in cost {
            if c < 0 {
                all_nonneg = false;
            } else if c > 0 {
                all_nonpos = false;
            }
            if !all_nonneg && !all_nonpos {
                return false;
            }
        }

        (!free.lower && down == 0 && all_nonneg) || (!free.upper && up == 0 && all_nonpos)
    }
}
