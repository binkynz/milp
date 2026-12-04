//! Cover-row opener-drop improvement heuristic opening one column to close multiple others.

pub(crate) mod ranking {
    //! Rank the closed opening columns by the need they could take over and order the open ones for closing, reading only the open columns' gated columns and the rows they leave in need, because a move tries only one open and the closes that open could serve, and the need that closing the open columns would leave is what an open has to cover.

    use std::cmp::Ordering;
    use std::collections::BTreeMap;

    use milp_core::lp::structure::opening;
    use milp_simplex::bound;

    use crate::heur::improvement::place;

    // The moves a ranking gives, in the order to try them: the column to open, none for a move that
    // only closes, its cost, and the columns to close with what each cost at the point.
    pub(crate) type Moves = Vec<(Option<usize>, i64, Vec<(usize, i128)>)>;

    // The ranking of the opening columns at the point as it stands, read from the open columns'
    // gated columns and the terms of the rows they leave in need. An open column could close once a
    // closed one opens when, on every side of a row its closing leaves in need, the room the rows'
    // other columns have left, with what the opened one's gated columns add, takes that need. Every
    // entry read is counted, and every side checked; a closed column is checked only against the
    // open columns whose first side short its gated columns reach.
    pub(crate) struct Ranking<'r> {
        openers: &'r opening::Openers,
        // Per column, the openers that gate it, by their place in the list, with its capacity.
        gates: &'r [Vec<(usize, i128)>],
        steer: &'r [Option<f64>],
        costs: &'r [i64],
    }

    impl<'r> Ranking<'r> {
        pub(crate) fn new(
            openers: &'r opening::Openers,
            gates: &'r [Vec<(usize, i128)>],
            steer: &'r [Option<f64>],
            costs: &'r [i64],
        ) -> Ranking<'r> {
            Ranking {
                openers,
                gates,
                steer,
                costs,
            }
        }

        // The moves to try: first, closing the open columns that could close alone, those whose
        // every side in need the room the rows' other columns have left could take; then each
        // closed column to open, with its cost and the open columns it could then serve, those
        // whose every side that room falls short on its gated columns could make up. The columns
        // to close are in the order they would be closed: least valued first at the steering point
        // when one is given, then the costliest at the point, then the least used, then column
        // order, each with what it costs at the point; the closed columns are ranked by what
        // closing those would save less their own cost, then cost, then column order, and one whose
        // saving is not positive is left out.
        pub(crate) fn rank(&self, place: &mut place::Place) -> Moves {
            let listed = self.openers.openers();
            let mut open: Vec<(Option<f64>, i128, i128, usize, Vec<((usize, usize), i128)>)> =
                Vec::new();
            for (opener, steer) in listed.iter().zip(self.steer) {
                let column = opener.column().slot();
                if place.value(column) >= 1 {
                    let (held, used, needs) = self.supply(place, opener);
                    open.push((*steer, held, used, column, needs));
                }
            }
            let steered = open.iter().any(|(steer, ..)| steer.is_some());
            open.sort_by(|a, b| {
                let by_point = match steered {
                    true => {
                        a.0.unwrap_or(f64::INFINITY)
                            .total_cmp(&b.0.unwrap_or(f64::INFINITY))
                    }
                    false => Ordering::Equal,
                };
                by_point
                    .then(b.1.cmp(&a.1))
                    .then(a.2.cmp(&b.2))
                    .then(a.3.cmp(&b.3))
            });
            let mut keys: Vec<(usize, usize)> = open
                .iter()
                .flat_map(|(.., needs)| needs.iter().map(|(key, _)| *key))
                .collect();
            keys.sort_unstable();
            keys.dedup();
            let columns: Vec<usize> = open.iter().map(|(_, _, _, column, _)| *column).collect();
            let room = room::Room::read(self.openers, self.gates, place, keys, &columns);
            // Each open column's sides whose need the room left without it falls short of, and by
            // how much; one with none could close alone.
            let mut loose: Vec<(usize, i128)> = Vec::new();
            let mut short: Vec<Vec<((usize, usize), i128)>> = Vec::new();
            let mut first: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
            for (at, (_, held, _, closing, needs)) in open.iter().enumerate() {
                place.charge(needs.len());
                let lacking: Vec<((usize, usize), i128)> = needs
                    .iter()
                    .filter_map(|(key, need)| {
                        let left = room.left(at, *key);
                        let lack = need.saturating_sub(left);
                        (lack > 0).then_some((*key, lack))
                    })
                    .collect();
                match lacking.first() {
                    None => loose.push((*closing, *held)),
                    Some((key, _)) => first.entry(*key).or_default().push(at),
                }
                short.push(lacking);
            }
            let mut ranked: Vec<(i128, i64, usize, Vec<(usize, i128)>)> = Vec::new();
            for could in room.could.chunk_by(|(left, ..), (right, ..)| left == right) {
                let Some(opener) = could.first().and_then(|(index, ..)| listed.get(*index)) else {
                    continue;
                };
                let amount = |key: &(usize, usize)| {
                    could
                        .binary_search_by_key(key, |(_, side, _)| *side)
                        .ok()
                        .and_then(|found| could.get(found))
                        .map_or(0, |(.., amount)| *amount)
                };
                let column = opener.column().slot();
                let mut served: Vec<(usize, i128, usize)> = Vec::new();
                let mut checked = could.len();
                for key in could.iter().map(|(_, key, _)| key) {
                    for at in first.get(key).map_or(&[][..], Vec::as_slice) {
                        let lacking = short.get(*at).map_or(&[][..], Vec::as_slice);
                        checked = checked.saturating_add(lacking.len());
                        let covered = lacking.iter().all(|(key, lack)| amount(key) >= *lack);
                        if covered && let Some((_, held, _, closing, _)) = open.get(*at) {
                            served.push((*at, *held, *closing));
                        }
                    }
                }
                place.charge(checked);
                let cost = self.costs.get(column).copied().unwrap_or(0);
                let saving = served
                    .iter()
                    .fold(0_i128, |saving, (_, held, _)| saving.saturating_add(*held))
                    .saturating_sub(i128::from(cost));
                if saving > 0 {
                    served.sort_by_key(|(at, ..)| *at);
                    ranked.push((
                        saving,
                        cost,
                        column,
                        served
                            .into_iter()
                            .map(|(_, held, closing)| (closing, held))
                            .collect(),
                    ));
                }
            }
            ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
            let alone = (!loose.is_empty()).then_some((None, 0, loose));

            alone
                .into_iter()
                .chain(
                    ranked
                        .into_iter()
                        .map(|(_, cost, column, served)| (Some(column), cost, served)),
                )
                .collect()
        }

        // An open column's supply to each row's side past the row's slack, which is what the row
        // would lack were the column closed alone; what it and its gated columns cost at the point,
        // and how much they hold there.
        fn supply(
            &self,
            place: &mut place::Place,
            opener: &opening::Opener,
        ) -> (i128, i128, Vec<((usize, usize), i128)>) {
            let column = opener.column().slot();
            let mut held = i128::from(self.costs.get(column).copied().unwrap_or(0))
                .saturating_mul(place.value(column));
            let mut used: i128 = 0;
            // Each supply as it is read, summed per side below in the order read.
            let mut supplied: Vec<((usize, usize), i128)> = Vec::new();
            for (gated, _) in opener.gated() {
                let slot = gated.slot();
                let value = place.value(slot);
                if value == 0 {
                    continue;
                }
                held = held.saturating_add(
                    i128::from(self.costs.get(slot).copied().unwrap_or(0)).saturating_mul(value),
                );
                used = used.saturating_add(value.saturating_abs());
                place.charge(place.rows_of(slot).len());
                for (row, a) in place.rows_of(slot) {
                    let (row, a) = (*row, *a);
                    let toward = i128::from(a).saturating_mul(value);
                    if let Some(side) = Ranking::side(place, row, toward) {
                        supplied.push((Ranking::key(row, side), toward.saturating_abs()));
                    }
                }
            }
            // A stable sort keeps each side's supplies in the order read, so each sum is taken as
            // it was read.
            supplied.sort_by_key(|(key, _)| *key);
            let summed = supplied.into_iter().fold(
                Vec::new(),
                |mut summed: Vec<((usize, usize), i128)>, (key, amount)| {
                    match summed.last_mut() {
                        Some((last, sum)) if *last == key => *sum = sum.saturating_add(amount),
                        _ => summed.push((key, amount)),
                    }
                    summed
                },
            );
            let needs = summed
                .into_iter()
                .map(|(key, amount)| (key, amount.saturating_sub(Ranking::slack(place, key))))
                .filter(|(_, short)| *short > 0)
                .collect();

            (held, used, needs)
        }

        // The side of the row a change of activity of this sign meets it from; none when the side it
        // moves towards is open.
        pub(crate) fn side(place: &place::Place, row: usize, toward: i128) -> Option<bound::Side> {
            let (lower, upper) = place.side(row);
            match toward.cmp(&0) {
                Ordering::Greater if lower > -place::Place::OPEN / 2 => Some(bound::Side::Lower),
                Ordering::Less if upper < place::Place::OPEN / 2 => Some(bound::Side::Upper),
                _ => None,
            }
        }

        // A row's side as a key that sorts, the lower side first.
        pub(crate) fn key(row: usize, side: bound::Side) -> (usize, usize) {
            match side {
                bound::Side::Lower => (row, 0),
                bound::Side::Upper => (row, 1),
            }
        }

        // How far the row's activity is from the side the key names.
        fn slack(place: &place::Place, (row, side): (usize, usize)) -> i128 {
            let (low, high) = place.side(row);
            let activity = place.activity(row);
            match side {
                0 => activity.saturating_sub(low),
                _ => high.saturating_sub(activity),
            }
            .max(0)
        }
    }

    pub(crate) mod room {
        use milp_core::lp::structure::opening;

        use crate::heur::coverdrop::ranking;
        use crate::heur::improvement::place;

        // The room the rows in need have left, per side as `(row, side)`, each side by its place in the
        // sorted list of the sides in need: what columns whose gates are all open could still add towards
        // the side, of that what the gated columns of each open column, by its place in the closing
        // order, could, and per closed opener, by its place in the openers' list, what its gated columns
        // could add once it opens. Flat lists searched by place, since a ranking reads each side for
        // every open column in need of it.
        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        pub(crate) struct Room {
            pub(crate) keys: Vec<(usize, usize)>,
            pub(crate) free: Vec<i128>,
            // Per open column, the sides by their place with what its gated columns could add, in place
            // order, each place once.
            pub(crate) own: Vec<Vec<(usize, i128)>>,
            // Per closed opener and side, in that order, each pair once.
            pub(crate) could: Vec<(usize, (usize, usize), i128)>,
        }

        impl Room {
            // The room the rows in need have left, read from their terms: per side, what columns whose
            // gates are all open could still add towards it, and of that what each open column's gated
            // columns could; and per closed opener, by its place in the list, what its gated columns
            // could add there once it opens, up to their capacities.
            pub(crate) fn read(
                openers: &opening::Openers,
                gates: &[Vec<(usize, i128)>],
                place: &mut place::Place,
                keys: Vec<(usize, usize)>,
                columns: &[usize],
            ) -> Room {
                let listed = openers.openers();
                // Each open column's place in the closing order, by column, searched in place of a map.
                let mut at_of: Vec<(usize, usize)> = columns
                    .iter()
                    .enumerate()
                    .map(|(at, column)| (*column, at))
                    .collect();
                at_of.sort_by_key(|(column, _)| *column);
                let at_of = at_of.into_iter().fold(
                    Vec::new(),
                    |mut at_of: Vec<(usize, usize)>, (column, at)| {
                        match at_of.last_mut() {
                            Some((last, held)) if *last == column => *held = at,
                            _ => at_of.push((column, at)),
                        }
                        at_of
                    },
                );
                let at_of = |column: usize| {
                    at_of
                        .binary_search_by_key(&column, |(listed, _)| *listed)
                        .ok()
                        .and_then(|found| at_of.get(found))
                        .map(|(_, at)| *at)
                };
                let mut open: Vec<i128> = vec![0; keys.len()];
                let mut own: Vec<Vec<(usize, i128)>> = vec![Vec::new(); columns.len()];
                // What each closed opener's gated columns could add to a side, as read.
                let mut could: Vec<(usize, (usize, usize), i128)> = Vec::new();
                for (place_of, key) in keys.iter().enumerate() {
                    let (row, _) = *key;
                    place.charge(place.terms(row).len());
                    for (slot, a) in place
                        .terms(row)
                        .iter()
                        .map(|(column, a)| (column.slot(), *a))
                    {
                        let gates = gates.get(slot).map_or(&[][..], Vec::as_slice);
                        let capacity = gates
                            .iter()
                            .map(|(_, capacity)| *capacity)
                            .min()
                            .unwrap_or(i128::MAX)
                            .min(place.range(slot).1);
                        let free = capacity.saturating_sub(place.value(slot)).max(0);
                        let toward = i128::from(a).saturating_mul(free);
                        if ranking::Ranking::side(place, row, toward)
                            .map(|side| ranking::Ranking::key(row, side))
                            != Some(*key)
                        {
                            continue;
                        }
                        let amount = toward.saturating_abs();
                        // The gates still shut: how many, and the first.
                        let (shut, first) = gates
                            .iter()
                            .filter_map(|(index, _)| {
                                let gate = listed.get(*index)?.column().slot();
                                (place.value(gate) == 0).then_some(*index)
                            })
                            .fold((0_usize, None), |(shut, first), index| {
                                (shut.saturating_add(1), first.or(Some(index)))
                            });
                        match (shut, first) {
                            (0, _) => {
                                if let Some(entry) = open.get_mut(place_of) {
                                    *entry = entry.saturating_add(amount);
                                }
                                for (index, _) in gates {
                                    let Some(listed) = listed
                                        .get(*index)
                                        .and_then(|opener| at_of(opener.column().slot()))
                                        .and_then(|at| own.get_mut(at))
                                    else {
                                        continue;
                                    };
                                    // Sides come in place order, so a side already listed is the last.
                                    match listed.last_mut() {
                                        Some((last, entry)) if *last == place_of => {
                                            *entry = entry.saturating_add(amount);
                                        }
                                        _ => listed.push((place_of, amount)),
                                    }
                                }
                            }
                            (1, Some(index)) => {
                                let gate = listed
                                    .get(index)
                                    .map_or(usize::MAX, |opener| opener.column().slot());
                                if place.range(gate).1 >= 1 && place.allowed(gate, 1) {
                                    could.push((index, *key, amount));
                                }
                            }
                            _ => {}
                        }
                    }
                }

                // A stable sort keeps each opener's amounts for a side in the order read, so each sum
                // is taken as it was read.
                could.sort_by_key(|(index, key, _)| (*index, *key));
                let could = could.into_iter().fold(
                    Vec::new(),
                    |mut summed: Vec<(usize, (usize, usize), i128)>, (index, key, amount)| {
                        match summed.last_mut() {
                            Some((last, side, sum)) if (*last, *side) == (index, key) => {
                                *sum = sum.saturating_add(amount);
                            }
                            _ => summed.push((index, key, amount)),
                        }
                        summed
                    },
                );

                Room {
                    keys,
                    free: open,
                    own,
                    could,
                }
            }

            // What columns whose gates are all open could add towards the side, less what the open
            // column's own gated columns could.
            pub(crate) fn left(&self, at: usize, key: (usize, usize)) -> i128 {
                let Ok(place) = self.keys.binary_search(&key) else {
                    return 0;
                };
                let own = self
                    .own
                    .get(at)
                    .and_then(|listed| {
                        let found = listed
                            .binary_search_by_key(&place, |(listed, _)| *listed)
                            .ok()?;
                        listed.get(found).map(|(_, amount)| *amount)
                    })
                    .unwrap_or(0);

                self.free
                    .get(place)
                    .copied()
                    .unwrap_or(0)
                    .saturating_sub(own)
            }
        }
    }
}

use std::sync::Arc;

use milp_core::lp::structure::opening;
use milp_core::model::{column, level, problem};
use milp_core::space::point;

use crate::heur::candidate;
use crate::heur::improvement::{self, place, trial};

/// Local improvement heuristic that opens one closed opening column and closes open ones whose
/// coverage it can absorb, keeping moves that strictly reduce the level's objective.
#[derive(Clone, Debug)]
pub struct CoverDrop {
    place: place::Place,
    costs: Vec<i64>,
    openers: opening::Openers,
    gates: Vec<Vec<(usize, i128)>>,
    steer: Vec<Option<f64>>,
    phase: phase::Phase,
    kept: Option<point::Point>,
}

impl CoverDrop {
    // A close of a column gating many others mends a row or two for each of them.
    const STEPS: usize = 160;

    /// Detects the opening columns of `problem` under caller upper `columns` limits.
    pub fn openers(
        problem: &problem::MipProblem,
        columns: &[(column::Id, i128)],
    ) -> opening::Openers {
        opening::Detection::new(problem).openers(columns)
    }

    /// Creates a `CoverDrop` search from `start` over `layout` and detected `openers`, optionally
    /// ordered by a relaxed steering point `steer`; returns `None` when `openers` is empty or
    /// `start` violates a row, bound, limit, or indicator record.
    pub fn new(
        layout: Arc<improvement::Layout>,
        level: level::Id,
        openers: opening::Openers,
        start: &point::Point,
        steer: Option<&point::Relaxed>,
    ) -> Option<CoverDrop> {
        if openers.openers().is_empty() {
            return None;
        }
        let problem = Arc::clone(layout.problem());
        let costs = improvement::Improvement::costs(&problem, level);
        let steer = openers
            .openers()
            .iter()
            .map(|opener| {
                steer
                    .filter(|point| point.width() == problem.columns().len())
                    .and_then(|point| point.value(opener.column()))
                    .filter(|value| value.is_finite())
            })
            .collect();
        let gates = openers.openers().iter().enumerate().fold(
            vec![Vec::new(); problem.columns().len()],
            |mut gates: Vec<Vec<(usize, i128)>>, (index, opener)| {
                for (column, capacity) in opener.gated() {
                    if let Some(list) = gates.get_mut(column.slot()) {
                        list.push((index, *capacity));
                    }
                }
                gates
            },
        );
        let mut place = place::Place::new(layout, start)?;
        // The detection's reading and one of the gated lists, to index them by column.
        let indexed: usize = openers
            .openers()
            .iter()
            .map(|opener| opener.gated().len())
            .sum();
        place.charge(usize::try_from(openers.read()).unwrap_or(usize::MAX));
        place.charge(indexed);

        Some(CoverDrop {
            place,
            costs,
            openers,
            gates,
            steer,
            phase: phase::Phase::Ranking,
            kept: None,
        })
    }

    /// Returns total entries read so far (including opener detection and indexing).
    pub fn touched(&self) -> u64 {
        self.place.touched()
    }

    /// Takes the most recently kept improved candidate, if any since the last call.
    pub fn take(&mut self) -> Option<candidate::Candidate> {
        self.kept.take().map(candidate::Candidate::Complete)
    }

    /// Advances until `limit` entries have been read, no moves remain, or (under
    /// [`improvement::Until::Kept`]) a single improving move is kept.
    pub fn advance(&mut self, limit: u64, until: improvement::Until) -> improvement::Stride {
        loop {
            if self.place.touched() >= limit {
                return improvement::Stride::Paused;
            }
            self.phase = match std::mem::replace(&mut self.phase, phase::Phase::Exhausted) {
                phase::Phase::Ranking => phase::Phase::Opening {
                    candidates: ranking::Ranking::new(
                        &self.openers,
                        &self.gates,
                        &self.steer,
                        &self.costs,
                    )
                    .rank(&mut self.place),
                    at: 0,
                    kept: 0,
                },
                phase::Phase::Opening {
                    candidates,
                    at,
                    kept,
                } => self.open(candidates, at, kept),
                phase::Phase::Dropping {
                    candidates,
                    at,
                    kept,
                    mark,
                    change,
                    next,
                } => {
                    let (phase, closed) = self.close(candidates, at, kept, mark, change, next);
                    if closed && until == improvement::Until::Kept {
                        self.phase = phase;
                        return improvement::Stride::Kept;
                    }
                    phase
                }
                phase::Phase::Exhausted => return improvement::Stride::Exhausted,
            };
        }
    }

    // The open of the candidate at `at`, when what closing those it serves that are still open
    // would save passes its cost; the next candidate otherwise.
    fn open(&mut self, candidates: ranking::Moves, at: usize, kept: usize) -> phase::Phase {
        let Some((opened, cost, served)) = candidates.get(at) else {
            return match kept > 0 {
                true => phase::Phase::Ranking,
                false => phase::Phase::Exhausted,
            };
        };
        // A move kept since the ranking may have closed what this one would.
        self.place.charge(served.len());
        let saving = served
            .iter()
            .filter(|(closing, _)| self.place.value(*closing) != self.place.range(*closing).0)
            .fold(0_i128, |saving, (_, held)| saving.saturating_add(*held));
        let mark = self.place.mark();
        let trial = trial::Trial::reaching(&self.costs, CoverDrop::STEPS);
        let tried = match opened {
            _ if saving <= i128::from(*cost) => None,
            Some(opened) => {
                let upper = self.place.range(*opened).1.min(1);
                trial.run_to(&mut self.place, *opened, upper)
            }
            None => Some((0, 0.0)),
        };

        match tried {
            Some((change, _)) => phase::Phase::Dropping {
                candidates,
                at,
                kept,
                mark,
                change,
                next: 0,
            },
            None => {
                self.place.undo(mark);
                phase::Phase::Opening {
                    candidates,
                    at: at.saturating_add(1),
                    kept,
                }
            }
        }
    }

    // The close of the next column the move's candidate serves, taken back when its rows cannot
    // be mended; once none is left, the move judged whole: kept, with its point, when it lowers
    // the objective, and taken back to its mark otherwise; and whether this step kept a move.
    fn close(
        &mut self,
        candidates: ranking::Moves,
        at: usize,
        kept: usize,
        mark: usize,
        change: i128,
        next: usize,
    ) -> (phase::Phase, bool) {
        let closing = candidates
            .get(at)
            .and_then(|(_, _, served)| served.get(next))
            .map(|(closing, _)| *closing);
        if let Some(closing) = closing {
            let lower = self.place.range(closing).0;
            let mut change = change;
            if self.place.value(closing) != lower {
                let before = self.place.mark();
                let trial = trial::Trial::reaching(&self.costs, CoverDrop::STEPS);
                match trial.run_to(&mut self.place, closing, lower) {
                    Some((dropped, _)) => change = change.saturating_add(dropped),
                    None => self.place.undo(before),
                }
            }
            return (
                phase::Phase::Dropping {
                    candidates,
                    at,
                    kept,
                    mark,
                    change,
                    next: next.saturating_add(1),
                },
                false,
            );
        }

        if change < 0 {
            self.kept = self.place.point();
            return (
                phase::Phase::Opening {
                    candidates,
                    at: at.saturating_add(1),
                    kept: kept.saturating_add(1),
                },
                self.kept.is_some(),
            );
        }
        self.place.undo(mark);

        (
            phase::Phase::Opening {
                candidates,
                at: at.saturating_add(1),
                kept,
            },
            false,
        )
    }
}

pub(crate) mod phase {
    use crate::heur::coverdrop::ranking;

    // Where the run stands: ranking the opening columns from the point as it stands; opening the
    // ranked closed columns in turn (none for a move that only closes), from the one at `at`, each
    // with its cost and the open columns it could serve in the order they would be closed, with
    // what each cost at the ranking, and the moves kept since the ranking counted;
    // closing those of the one at `at` in turn, from `next`, with the objective's change since the
    // move began at `mark` summed; or done, once the ranked columns were all tried with no move
    // kept.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum Phase {
        Ranking,
        Opening {
            candidates: ranking::Moves,
            at: usize,
            kept: usize,
        },
        Dropping {
            candidates: ranking::Moves,
            at: usize,
            kept: usize,
            mark: usize,
            change: i128,
            next: usize,
        },
        Exhausted,
    }
}
