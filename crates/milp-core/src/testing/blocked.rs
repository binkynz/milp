//! Draw tiny lexicographic programs made of groups of columns with rows inside each group, and now and then something that ties groups together, so a reading of which columns may be solved apart is tested against enumeration on programs that split and programs that do not.

use milp_simplex::{column, row as engine_row};

use crate::model::column as core_column;
use crate::model::{builder, level, problem, row, tie};
use crate::testing::rng;

// A lexicographic program in groups: two or three groups of two or three integer columns in
// small boxes, one or two rows over each group's own columns that a drawn point meets, and two
// or three levels, each a sum of costs over every group. Drawn on top, each on some seeds: a row
// across two groups; a floor column, `z − Σ h·x ≥ L` or `−z + Σ h·x ≤ U` over each group, that a
// level costs alone, sometimes with a row a second cost or a weight below zero that breaks that shape; a level held
// within an amount or a share of its value; a tie coordinate over two groups' columns; and an
// indicator record across two groups with the row that states it. Each level a later one
// follows is held by a row over its costs, except one that costs the floor alone. Rows list
// their terms by column slot, in slot order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Blocked {
    pub boxes: Vec<(i64, i64)>,
    pub groups: Vec<Vec<usize>>,
    pub floor: Option<usize>,
    pub rows: Vec<(Vec<(usize, i64)>, engine_row::Range)>,
    pub levels: Vec<(Vec<(usize, i64)>, level::Rule)>,
    pub ties: Vec<(u32, usize, i64)>,
    pub records: Vec<(usize, usize, usize)>,
}

impl Blocked {
    const FLOOR: i64 = 9;

    pub fn draw(seed: u64) -> Blocked {
        let mut rng = rng::Rng::new(seed, 0xB10C_5EED);
        let mut boxes: Vec<(i64, i64)> = Vec::new();
        let groups: Vec<Vec<usize>> = (0..rng.range(2, 3))
            .map(|_| {
                (0..rng.range(2, 3))
                    .map(|_| {
                        boxes.push((0, Blocked::signed(rng.range(1, 2))));
                        boxes.len().saturating_sub(1)
                    })
                    .collect()
            })
            .collect();
        let met: Vec<i64> = boxes
            .iter()
            .map(|(_, upper)| Blocked::signed(rng.range(0, upper.unsigned_abs())))
            .collect();
        let at = |slot: &usize| met.get(*slot).copied().unwrap_or(0);
        let mut rows: Vec<(Vec<(usize, i64)>, engine_row::Range)> = Vec::new();
        for group in &groups {
            for _ in 0..rng.range(1, 2) {
                let terms: Vec<(usize, i64)> = group
                    .iter()
                    .map(|slot| (*slot, Blocked::signed(rng.range(0, 3)) - 1))
                    .filter(|(_, entry)| *entry != 0)
                    .collect();
                let activity: i64 = terms.iter().map(|(slot, entry)| entry * at(slot)).sum();
                let range = match rng.range(0, 2) {
                    0 => engine_row::Range::AtMost(activity + Blocked::signed(rng.range(0, 1))),
                    1 => engine_row::Range::AtLeast(activity - Blocked::signed(rng.range(0, 1))),
                    _ => engine_row::Range::Equal(activity),
                };
                rows.push((terms, range));
            }
        }
        let pick = |rng: &mut rng::Rng, group: &[usize]| {
            let last = u64::try_from(group.len().saturating_sub(1)).unwrap_or(0);
            let place = usize::try_from(rng.range(0, last)).unwrap_or(0);

            group.get(place).copied().unwrap_or(0)
        };
        let (first, second) = (
            groups.first().cloned().unwrap_or_default(),
            groups.get(1).cloned().unwrap_or_default(),
        );
        if rng.range(0, 3) == 0 {
            let mut terms = vec![(pick(&mut rng, &first), 1), (pick(&mut rng, &second), 1)];
            terms.sort_unstable();
            let activity: i64 = terms.iter().map(|(slot, entry)| entry * at(slot)).sum();
            rows.push((terms, engine_row::Range::AtMost(activity + 1)));
        }
        let floor = (rng.range(0, 1) == 0).then(|| {
            boxes.push((0, Blocked::FLOOR));
            boxes.len().saturating_sub(1)
        });
        if let Some(floor) = floor {
            for group in &groups {
                let lifted: Vec<(usize, i64)> = group
                    .iter()
                    .take(2)
                    .map(|slot| (*slot, Blocked::signed(rng.range(0, 2))))
                    .filter(|(_, entry)| *entry != 0)
                    .collect();
                let least = Blocked::signed(rng.range(0, 1));
                rows.push(match rng.range(0, 1) {
                    0 => (
                        lifted
                            .iter()
                            .map(|(slot, entry)| (*slot, -entry))
                            .chain([(floor, 1)])
                            .collect(),
                        engine_row::Range::AtLeast(least),
                    ),
                    _ => (
                        lifted.iter().copied().chain([(floor, -1)]).collect(),
                        engine_row::Range::AtMost(-least),
                    ),
                });
            }
            // A row that holds the floor as no least value: the floor then ties what it reads.
            if rng.range(0, 5) == 0 {
                let mut terms = vec![(pick(&mut rng, &first), 1), (floor, 1)];
                terms.sort_unstable();
                rows.push((terms, engine_row::Range::AtMost(Blocked::FLOOR + 2)));
            }
        }
        let records = match rng.range(0, 3) {
            0 => {
                let literal = first
                    .iter()
                    .copied()
                    .find(|slot| boxes.get(*slot) == Some(&(0, 1)));
                let forced = pick(&mut rng, &second);
                let upper = boxes.get(forced).map_or(1, |(_, upper)| *upper);
                literal
                    .map(|literal| {
                        let mut terms = vec![(literal, upper), (forced, 1)];
                        terms.sort_unstable();
                        rows.push((terms, engine_row::Range::AtMost(upper)));

                        vec![(literal, forced, rows.len().saturating_sub(1))]
                    })
                    .unwrap_or_default()
            }
            _ => Vec::new(),
        };
        let costs = |rng: &mut rng::Rng| -> Vec<(usize, i64)> {
            groups
                .iter()
                .flatten()
                .map(|slot| (*slot, Blocked::signed(rng.range(0, 4)) - 1))
                .filter(|(_, cost)| *cost != 0)
                .collect()
        };
        let mut aims: Vec<Vec<(usize, i64)>> =
            (0..rng.range(1, 2)).map(|_| costs(&mut rng)).collect();
        if let Some(floor) = floor {
            aims.push(match rng.range(0, 6) {
                // A second cost beside the floor, or the floor pushed up: no threshold.
                0 => vec![(pick(&mut rng, &first), 1), (floor, 1)],
                1 => vec![(floor, -1)],
                _ => vec![(floor, Blocked::signed(rng.range(1, 2)))],
            });
        }
        let aims = rng.shuffle(aims);
        let loose = rng.range(0, 5) == 0;
        let levels = aims
            .into_iter()
            .enumerate()
            .map(|(place, mut costs)| {
                costs.sort_unstable();
                let rule = match (loose && place == 0, rng.range(0, 1)) {
                    (false, _) => level::Rule::Exact,
                    (true, 0) => level::Rule::Absolute { amount: 1 },
                    (true, _) => level::Rule::Tolerance {
                        numerator: 1,
                        denominator: 2,
                    },
                };

                (costs, rule)
            })
            .collect();
        let mut ties: Vec<(u32, usize, i64)> = groups
            .iter()
            .flatten()
            .zip(0_u32..)
            .map(|(slot, coordinate)| (coordinate, *slot, 1))
            .collect();
        if rng.range(0, 3) == 0
            && let (Some(one), Some(other)) = (first.first(), second.first())
            && let Some(joined) = ties
                .iter()
                .find(|(_, slot, _)| slot == one)
                .map(|(coordinate, _, _)| *coordinate)
        {
            for entry in ties.iter_mut().filter(|(_, slot, _)| slot == other) {
                entry.0 = joined;
            }
        }

        Blocked {
            boxes,
            groups,
            floor,
            rows,
            levels,
            ties,
            records,
        }
    }

    // The problem, the floor continuous on even seeds of its own drawing so both kinds are read;
    // none when a row has no point in the boxes.
    pub fn problem(&self) -> Option<problem::MipProblem> {
        let mut built = builder::Builder::new();
        for (slot, (lower, upper)) in self.boxes.iter().enumerate() {
            let kind = match Some(slot) == self.floor && self.rows.len().is_multiple_of(2) {
                true => core_column::Integrality::Continuous,
                false => core_column::Integrality::Integer,
            };
            built
                .column(column::Bounds::new(*lower, *upper).ok()?, kind)
                .ok()?;
        }
        let column = |slot: &usize| u32::try_from(*slot).ok().map(core_column::Id::new);
        let terms = |listed: &[(usize, i64)]| {
            listed
                .iter()
                .map(|(slot, entry)| Some((column(slot)?, *entry)))
                .collect::<Option<Vec<_>>>()
        };
        let mut ids: Vec<Option<row::Id>> = Vec::with_capacity(self.rows.len());
        for (slot, (listed, range)) in self.rows.iter().enumerate() {
            if listed.is_empty() {
                ids.push(None);
                continue;
            }
            let tag = row::Tag::new(u32::try_from(slot).ok()?);
            ids.push(Some(
                built
                    .row(terms(listed)?, *range, row::Origin::Model(tag))
                    .ok()?,
            ));
        }
        for (literal, forced, row) in &self.records {
            built
                .indicator(
                    column(literal)?,
                    column(forced)?,
                    ids.get(*row).copied().flatten()?,
                )
                .ok()?;
        }
        let last = self.levels.len().saturating_sub(1);
        for (place, (costs, rule)) in self.levels.iter().enumerate() {
            let objective = built.objective(terms(costs)?).ok()?;
            let id = level::Id::new(u32::try_from(place).ok()?);
            let alone = matches!(costs.as_slice(), [(slot, _)] if Some(*slot) == self.floor);
            let (held, position) = match (place == last, alone) {
                (true, _) => (None, level::Position::Last),
                (false, true) => (None, level::Position::Earlier),
                (false, false) => (
                    Some(
                        built
                            .row(
                                terms(costs)?,
                                engine_row::Range::AtMost(column::Bounds::LIMIT),
                                row::Origin::Level(id),
                            )
                            .ok()?,
                    ),
                    level::Position::Earlier,
                ),
            };
            built
                .level(level::Level::new(
                    objective,
                    0,
                    Some(1),
                    *rule,
                    held,
                    position,
                ))
                .ok()?;
        }
        for (slot, listed, scale) in &self.ties {
            built
                .tie(tie::Entry::new(
                    tie::Coordinate::new(*slot),
                    column(listed)?,
                    *scale,
                ))
                .ok()?;
        }

        Some(built.build())
    }

    fn signed(value: u64) -> i64 {
        i64::try_from(value).unwrap_or(i64::MAX)
    }
}
