//! Expose separate primal and ranked read views over the working problem, because primal passes must never read costs while column passes need exact lexicographic and tie data.

use milp_simplex::column;

use crate::model::column as core_column;
use crate::presolve::protected::guard;
use crate::presolve::working;
use crate::presolve::working::reshape::cost;
use crate::presolve::working::row::{self, liveness, locks};

// What a primal pass reads of the working problem. It gives no objective, offset or tie order,
// only whether something ranks a column.
#[derive(Clone, Copy)]
pub(crate) struct Primal<'w> {
    working: &'w working::Working,
}

impl<'w> Primal<'w> {
    pub(crate) fn new(working: &'w working::Working) -> Primal<'w> {
        Primal { working }
    }

    // A standing row a pass may read: one set aside is not shown.
    pub(crate) fn row(&self, slot: u32) -> Option<&'w row::Row> {
        self.working
            .rows()
            .get(usize::try_from(slot).ok()?)
            .filter(|listed| listed.liveness() == liveness::Liveness::Live)
            .filter(|listed| listed.guard() != guard::Guard::Aside)
    }

    pub(crate) fn boxes(&self) -> &'w [column::Bounds] {
        self.working.boxes()
    }

    // Each column's free sides by slot; empty where no side is free.
    pub(crate) fn opens(&self) -> &'w [row::open::Open] {
        self.working.opens()
    }

    pub(crate) fn open(&self, column: u32) -> row::open::Open {
        row::open::Open::at(
            self.working.opens(),
            usize::try_from(column).unwrap_or(usize::MAX),
        )
    }

    pub(crate) fn integrality(&self, column: u32) -> core_column::Integrality {
        usize::try_from(column)
            .ok()
            .and_then(|slot| self.working.integrality().get(slot))
            .copied()
            .unwrap_or(core_column::Integrality::Integer)
    }

    pub(crate) fn integrality_slice(&self) -> &'w [core_column::Integrality] {
        self.working.integrality()
    }

    pub(crate) fn rows_len(&self) -> u32 {
        u32::try_from(self.working.rows().len()).unwrap_or(u32::MAX)
    }

    pub(crate) fn nonzeros(&self) -> u64 {
        self.working.live_nonzeros()
    }

    pub(crate) fn columns(&self) -> u32 {
        u32::try_from(self.working.boxes().len()).unwrap_or(u32::MAX)
    }

    pub(crate) fn guard(&self, column: u32) -> guard::Guard {
        self.working
            .protected()
            .column(usize::try_from(column).unwrap_or(usize::MAX))
    }

    pub(crate) fn cost(&self, column: u32) -> cost::Cost {
        usize::try_from(column)
            .ok()
            .and_then(|slot| self.working.costs().get(slot))
            .copied()
            .unwrap_or(cost::Cost::Named)
    }

    pub(crate) fn substituted(&self, column: u32) -> bool {
        usize::try_from(column)
            .ok()
            .is_some_and(|slot| self.working.is_substituted(slot))
    }

    pub(crate) fn column_view(&self) -> row::ColumnView<'w> {
        self.working.column_view()
    }

    pub(crate) fn probe_matrix(&self) -> working::probe::WorkingMatrix<'w> {
        working::probe::WorkingMatrix::new(self.working)
    }

    // The sides of standing rows that stop the column from rising and from falling, and one
    // up-lock when it is protected, since a hold may lower it.
    pub(crate) fn locks(&self, column: u32) -> locks::Locks {
        let rows = usize::try_from(column)
            .ok()
            .and_then(|slot| self.working.by_column().get(slot))
            .map_or(&[][..], Vec::as_slice);
        let (up, down) = rows
            .iter()
            .filter_map(|(slot, a)| {
                let listed = self.row(*slot)?;
                let (rising, falling) = (listed.upper().is_some(), listed.lower().is_some());
                Some(match *a > 0 {
                    true => (u32::from(rising), u32::from(falling)),
                    false => (u32::from(falling), u32::from(rising)),
                })
            })
            .fold((0_u32, 0_u32), |(up, down), (rising, falling)| {
                (up.saturating_add(rising), down.saturating_add(falling))
            });
        let held = u32::from(self.guard(column) != guard::Guard::Open);

        locks::Locks::new(up.saturating_add(held), down)
    }
}

pub(crate) mod bearing {
    use milp_simplex::column;

    use crate::presolve::protected::guard;
    use crate::presolve::working::row::{open, span};

    // A standing row as the column passes read it: the room its upper side leaves above its least
    // activity when it stops the activity from rising (a row a hold may lower always does, whatever
    // its range), the room its lower side leaves below its most when it stops it from falling,
    // whether some point of the boxes breaks it, its columns not at one value when they are exactly
    // two, and what its fixed columns add to its activity.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Bearing {
        pub(crate) rising: Option<i128>,
        pub(crate) falling: Option<i128>,
        pub(crate) force: Force,
        pub(crate) upper_force: Force,
        pub(crate) lower_force: Force,
        pub(crate) pair: Option<(u32, u32)>,
        pub(crate) constant: i128,
    }

    // Slack: met by every point of the boxes and never lowered by a hold.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Force {
        Slack,
        Binding,
    }

    impl Bearing {
        // The bearing of a row of these terms and sides, under its guard, over the boxes and free sides.
        pub(crate) fn of(
            terms: &[(u32, i64)],
            (lower, upper): (Option<i128>, Option<i128>),
            guard: guard::Guard,
            boxes: &[column::Bounds],
            opens: &[open::Open],
        ) -> Bearing {
            let held = |column: u32| {
                usize::try_from(column)
                    .ok()
                    .and_then(|slot| boxes.get(slot))
            };
            let is_open_side = |column: u32| {
                usize::try_from(column)
                    .ok()
                    .is_some_and(|slot| open::Open::at(opens, slot).any())
            };
            let mut open_cols = terms.iter().filter(|(column, _)| {
                is_open_side(*column)
                    || held(*column).is_none_or(|held| held.lower() < held.upper())
            });
            let pair = match (open_cols.next(), open_cols.next(), open_cols.next()) {
                (Some((one, _)), Some((other, _)), None) => Some((*one, *other)),
                _ => None,
            };
            let constant = terms
                .iter()
                .filter_map(|(column, a)| {
                    let held = held(*column)?;
                    (!is_open_side(*column) && held.lower() == held.upper())
                        .then(|| i128::from(*a) * i128::from(held.lower()))
                })
                .sum();
            let span = span::Span::over(terms, boxes, opens);
            // A row a level or a hold names may have its upper side lowered after presolve, to any
            // value, so it always stops its activity from rising and is never slack.
            let lowered = guard == guard::Guard::Kept;
            let slack = !lowered && span.is_some_and(|span| span.within(lower, upper));
            let rising = match (upper, span, lowered) {
                (Some(upper), Some(span), _) if span.open().0 == 0 => {
                    Some(upper.saturating_sub(span.least()))
                }
                (Some(_), _, _) | (None, _, true) => Some(i128::MAX),
                (None, _, false) => None,
            };
            let falling = match (lower, span) {
                (Some(lower), Some(span)) if span.open().1 == 0 => {
                    Some(span.most().saturating_sub(lower))
                }
                (Some(_), _) => Some(i128::MAX),
                (None, _) => None,
            };

            let upper_force = match (lowered, upper, span) {
                (false, None, _) => Force::Slack,
                (false, Some(upper), Some(span)) if span.open().1 == 0 && span.most() <= upper => {
                    Force::Slack
                }
                _ => Force::Binding,
            };
            let lower_force = match (lower, span) {
                (None, _) => Force::Slack,
                (Some(lower), Some(span)) if span.open().0 == 0 && span.least() >= lower => {
                    Force::Slack
                }
                _ => Force::Binding,
            };

            Bearing {
                rising,
                falling,
                force: match slack {
                    true => Force::Slack,
                    false => Force::Binding,
                },
                upper_force,
                lower_force,
                pair,
                constant,
            }
        }
    }
}

pub(crate) mod ranked {
    use milp_simplex::column;

    use crate::control::{job, tally};
    use crate::model::column as core_column;
    use crate::model::{level, problem};
    use crate::presolve::protected::guard;
    use crate::presolve::view::bearing;
    use crate::presolve::working;
    use crate::presolve::working::row::{self, liveness, locks, open};

    // What a column pass reads of the working problem: every standing row, one set aside included,
    // since a row a record states still holds at every point; each row's bearing; each column's cost
    // in every objective and its tie entries; and whether an objective decides, which it does when
    // some level over it is held at its value or is the last: a point strictly worse on it is then
    // no best point, whatever the tie order says. A level held within a tolerance does not decide.
    #[derive(Clone, Debug)]
    pub(crate) struct Ranked<'w> {
        working: &'w working::Working,
        bearings: Vec<Option<bearing::Bearing>>,
        costs: Vec<Vec<(u32, i64)>>,
        deciding: Vec<bool>,
        ties: Vec<Vec<(u32, i64)>>,
        plain: Vec<bool>,
        entries: u64,
    }

    impl<'w> Ranked<'w> {
        // The view of `working`, each row's and objective's reading stepped through `pace` as it is
        // read; the entries read so far once the pace stops. An idle pace never stops.
        pub(crate) fn new(
            working: &'w working::Working,
            problem: &problem::MipProblem,
            pace: &mut job::Pace,
        ) -> Result<Ranked<'w>, u64> {
            let width = working.boxes().len();
            let mut entries = 0_u64;
            let bearings = working
                .rows()
                .iter()
                .map(|listed| {
                    entries = entries.saturating_add(listed.entries());

                    match pace.step(tally::Tally::read(listed.entries()), listed.entries()) {
                        job::Verdict::Go => {
                            Ok(Ranked::bearing(listed, working.boxes(), working.opens()))
                        }
                        job::Verdict::Stop(_) => Err(entries),
                    }
                })
                .collect::<Result<Vec<_>, u64>>()?;
            let mut costs: Vec<Vec<(u32, i64)>> = vec![Vec::new(); width];
            let mut plain_costs = vec![true; width];
            for (slot, objective) in (0_u32..).zip(working.objectives()) {
                let read = u64::try_from(objective.len()).unwrap_or(u64::MAX);
                entries = entries.saturating_add(read);
                if let job::Verdict::Stop(_) = pace.step(tally::Tally::read(read), read) {
                    return Err(entries);
                }
                for (column, c) in objective.iter() {
                    let Ok(col_idx) = usize::try_from(column) else {
                        continue;
                    };
                    if let Ok(c_i64) = i64::try_from(c) {
                        if let Some(listed) = costs.get_mut(col_idx) {
                            listed.push((slot, c_i64));
                        }
                    } else if let Some(mark) = plain_costs.get_mut(col_idx) {
                        *mark = false;
                    }
                }
            }
            if working.substitutions().is_empty() {
                for objective in problem.objectives().objectives() {
                    let mut seen: Vec<u32> =
                        objective.terms().iter().map(|(col, _)| col.get()).collect();
                    seen.sort_unstable();
                    for pair in seen.windows(2) {
                        if let [one, other] = pair
                            && one == other
                            && let Ok(col_idx) = usize::try_from(*one)
                            && let Some(mark) = plain_costs.get_mut(col_idx)
                        {
                            *mark = false;
                        }
                    }
                }
            }
            let mut deciding = vec![false; problem.objectives().objectives().len()];
            for (_, level) in problem.objectives().levels() {
                let decides =
                    level.rule() == level::Rule::Exact || level.position() == level::Position::Last;
                if let (true, Some(mark)) = (decides, deciding.get_mut(level.objective().slot())) {
                    *mark = true;
                }
            }
            let mut ties: Vec<Vec<(u32, i64)>> = vec![Vec::new(); width];
            for entry in problem.tie().entries() {
                if let Some(listed) = ties.get_mut(entry.column().slot()) {
                    listed.push((entry.coordinate().get(), entry.scale()));
                }
            }
            for listed in &mut ties {
                listed.sort_unstable();
            }

            // A column a row or an objective names twice is compared by no pass, which read one
            // coefficient per row.
            let plain = working
                .by_column()
                .iter()
                .zip(&plain_costs)
                .map(|(rows, &cost_ok)| {
                    let once = |listed: &[(u32, i64)]| {
                        listed.windows(2).all(|pair| match pair {
                            [(one, _), (other, _)] => one != other,
                            _ => true,
                        })
                    };
                    once(rows) && cost_ok
                })
                .collect();

            Ok(Ranked {
                working,
                plain,
                bearings,
                costs,
                deciding,
                ties,
                entries,
            })
        }

        // What building the view read.
        pub(crate) fn entries(&self) -> u64 {
            self.entries
        }

        pub(crate) fn columns(&self) -> u32 {
            u32::try_from(self.working.boxes().len()).unwrap_or(u32::MAX)
        }

        pub(crate) fn bounds(&self, column: u32) -> Option<column::Bounds> {
            self.working
                .boxes()
                .get(usize::try_from(column).ok()?)
                .copied()
        }

        pub(crate) fn open(&self, column: u32) -> open::Open {
            open::Open::at(
                self.working.opens(),
                usize::try_from(column).unwrap_or(usize::MAX),
            )
        }

        pub(crate) fn integer(&self, column: u32) -> bool {
            usize::try_from(column)
                .ok()
                .and_then(|slot| self.working.integrality().get(slot))
                == Some(&core_column::Integrality::Integer)
        }

        // A standing row, one set aside included.
        pub(crate) fn row(&self, slot: u32) -> Option<&'w row::Row> {
            self.working
                .rows()
                .get(usize::try_from(slot).ok()?)
                .filter(|listed| listed.liveness() == liveness::Liveness::Live)
        }

        pub(crate) fn bearing_of(&self, slot: u32) -> Option<&bearing::Bearing> {
            self.bearings.get(usize::try_from(slot).ok()?)?.as_ref()
        }

        // The column's rows with its coefficient there, in row order, standing or not.
        pub(crate) fn rows_of(&self, column: u32) -> &'w [(u32, i64)] {
            usize::try_from(column)
                .ok()
                .and_then(|slot| self.working.by_column().get(slot))
                .map_or(&[][..], Vec::as_slice)
        }

        // The column's cost in each objective that names it, in objective order.
        pub(crate) fn costs(&self, column: u32) -> &[(u32, i64)] {
            usize::try_from(column)
                .ok()
                .and_then(|slot| self.costs.get(slot))
                .map_or(&[][..], Vec::as_slice)
        }

        pub(crate) fn decides(&self, objective: u32) -> bool {
            usize::try_from(objective)
                .ok()
                .and_then(|slot| self.deciding.get(slot))
                .copied()
                .unwrap_or(false)
        }

        // The column's tie entries as coordinate and scale, in coordinate order.
        pub(crate) fn ties(&self, column: u32) -> &[(u32, i64)] {
            usize::try_from(column)
                .ok()
                .and_then(|slot| self.ties.get(slot))
                .map_or(&[][..], Vec::as_slice)
        }

        // A finite-bounded integer column not at one value that nothing but the tie order
        // protects: one a column pass may fix, merge or raise in another's place.
        pub(crate) fn candidate(&self, column: u32) -> bool {
            let Ok(slot) = usize::try_from(column) else {
                return false;
            };
            let free = open::Open::at(self.working.opens(), slot);
            let open = !free.any()
                && self
                    .working
                    .boxes()
                    .get(slot)
                    .is_some_and(|held| held.lower() < held.upper());

            open && !self.working.is_substituted(slot)
                && self.integer(column)
                && self.plain.get(slot) == Some(&true)
                && self.working.protected().column(slot) != guard::Guard::Kept
        }

        // Any open column (integer or continuous, including one-sided free columns) with no
        // repeated term in any row or objective that nothing but the tie order protects: eligible
        // for exact lock-based dual fixing.
        pub(crate) fn dual_candidate(&self, column: u32) -> bool {
            let Ok(slot) = usize::try_from(column) else {
                return false;
            };
            let free = open::Open::at(self.working.opens(), slot);
            let open = !(free.lower && free.upper)
                && !self.working.is_substituted(slot)
                && self
                    .working
                    .boxes()
                    .get(slot)
                    .is_some_and(|held| free.any() || held.lower() < held.upper());

            open && self.plain.get(slot) == Some(&true)
                && self.working.protected().column(slot) != guard::Guard::Kept
        }

        // Exact up- and down-locks of `column` across every live row (including `Aside` and `Kept`
        // rows), skipping only `Guard::Open` rows whose exact activity span already stays within both
        // sides of the row. Returns the lock counts and the number of incidence entries read.
        pub(crate) fn locks(&self, column: u32) -> (locks::Locks, u64) {
            let rows = self.rows_of(column);
            let mut up = 0_u32;
            let mut down = 0_u32;
            for &(row_slot, a) in rows {
                if a == 0 {
                    continue;
                }
                let Some(listed) = self.row(row_slot) else {
                    continue;
                };
                // Only a live `Guard::Open` row already satisfied by every point of the boxes adds no
                // lock; `Guard::Kept` (level/hold rows) and `Guard::Aside` (indicator rows) always lock.
                let found = (listed.guard() == guard::Guard::Open)
                    .then(|| self.bearing_of(row_slot))
                    .flatten();
                if found.is_some_and(|found| found.force == bearing::Force::Slack) {
                    continue;
                }
                // A `Guard::Kept` row may have its upper side lowered by a later hold, so it always
                // blocks its activity from rising regardless of its initial upper side.
                let rising = match listed.guard() {
                    guard::Guard::Kept => true,
                    guard::Guard::Open => {
                        listed.upper().is_some()
                            && found
                                .is_none_or(|found| found.upper_force == bearing::Force::Binding)
                    }
                    guard::Guard::Aside | guard::Guard::Ranked => listed.upper().is_some(),
                };
                let falling = match listed.guard() {
                    guard::Guard::Open => {
                        listed.lower().is_some()
                            && found
                                .is_none_or(|found| found.lower_force == bearing::Force::Binding)
                    }
                    guard::Guard::Kept | guard::Guard::Aside | guard::Guard::Ranked => {
                        listed.lower().is_some()
                    }
                };
                if a > 0 {
                    up = up.saturating_add(u32::from(rising));
                    down = down.saturating_add(u32::from(falling));
                } else {
                    up = up.saturating_add(u32::from(falling));
                    down = down.saturating_add(u32::from(rising));
                }
            }
            let read = u64::try_from(rows.len()).unwrap_or(u64::MAX);

            (locks::Locks::new(up, down), read)
        }

        fn bearing(
            listed: &row::Row,
            boxes: &[column::Bounds],
            opens: &[open::Open],
        ) -> Option<bearing::Bearing> {
            if listed.liveness() == liveness::Liveness::Removed {
                return None;
            }

            Some(bearing::Bearing::of(
                listed.terms(),
                (listed.lower(), listed.upper()),
                listed.guard(),
                boxes,
                opens,
            ))
        }
    }
}
