//! Build programs whose columns belong to groups of several groupings at once, so detection is tested where groupings nest and where they cross.

use milp_simplex::{column, row};

use crate::model::column as core_column;
use crate::model::row as core_row;
use crate::model::{annotation, builder, level, problem};

// Rows each asking one, columns each covering one row and belonging to one group of every
// grouping, and one level counting the groups used of every grouping: a used column per group,
// `x − u ≤ 0` for each column and each of its groups, the gating rows of each grouping one
// group. A grouping in `floored` must use a group: its used columns are bounded by their columns,
// `u − Σ x ≤ 0`, in the grouping's group of rows, and `Σ u ≥ 1`. The rows asked and the columns go in in the order a seed
// shuffles; the used columns come first, a grouping at a time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grouping {
    pub groupings: usize,
    pub rows: u32,
    pub columns: Vec<(u32, Vec<u32>)>,
    pub floored: Vec<usize>,
}

impl Grouping {
    // The tags the program's rows carry.
    pub const COVER: u32 = 0;
    pub const GATE: u32 = 1;
    pub const USED: u32 = 3;
    pub const FLOOR: u32 = 4;

    // Three groups of the first grouping, each refined into two of the second.
    pub fn refining() -> Grouping {
        let columns = (0..3_u32)
            .flat_map(|outer| {
                (0..2_u32).flat_map(move |inner| {
                    (0..4_u32)
                        .filter(move |row| (outer + inner + row) % 2 == 0)
                        .map(move |row| (row, vec![outer, outer * 2 + inner]))
                })
            })
            .collect();

        Grouping {
            groupings: 2,
            rows: 4,
            columns,
            floored: Vec::new(),
        }
    }

    // A column for every pair of a group of the first grouping and a group of the second.
    pub fn crossing(first: u32, second: u32, floored: Vec<usize>) -> Grouping {
        let columns = (0..first)
            .flat_map(|a| (0..second).map(move |b| ((a + b) % second, vec![a, b])))
            .collect();

        Grouping {
            groupings: 2,
            rows: second,
            columns,
            floored,
        }
    }

    // Six groupings of eleven groups over 121 columns, column (a, b) in group a + k·b mod 11 of
    // grouping k, so every two groupings cross completely.
    pub fn six() -> Grouping {
        let columns = (0..11_u32)
            .flat_map(|a| {
                (0..11_u32).map(move |b| (b, (0..6_u32).map(|k| (a + k * b) % 11).collect()))
            })
            .collect();

        Grouping {
            groupings: 6,
            rows: 11,
            columns,
            floored: Vec::new(),
        }
    }

    // The groups of each grouping.
    pub fn groups(&self, grouping: usize) -> u32 {
        self.columns
            .iter()
            .filter_map(|(_, groups)| groups.get(grouping))
            .max()
            .map_or(0, |most| most + 1)
    }

    // The least level value over every point, for two groupings: every choice of groups used of
    // both, kept when each row has a column in groups used of both; none for other groupings.
    pub fn least(&self) -> Option<i128> {
        if self.groupings != 2 || self.groups(0) > 20 || self.groups(1) > 20 {
            return None;
        }
        let (first, second) = (self.groups(0), self.groups(1));
        let mut least: Option<u32> = None;
        for used in 1_u64..(1 << first) {
            let masks: Vec<u64> = (0..self.rows)
                .map(|row| {
                    self.columns
                        .iter()
                        .filter(|(covered, groups)| {
                            *covered == row
                                && groups.first().is_some_and(|group| used >> group & 1 == 1)
                        })
                        .filter_map(|(_, groups)| groups.get(1))
                        .fold(0, |mask, group| mask | 1 << group)
                })
                .collect();
            if masks.contains(&0) {
                continue;
            }
            for other in 1_u64..(1 << second) {
                if masks.iter().all(|mask| mask & other != 0) {
                    let count = used.count_ones() + other.count_ones();
                    least = Some(least.map_or(count, |least| least.min(count)));
                }
            }
        }

        least.map(i128::from)
    }

    // The program with its rows asked and its columns in the seed's order; each column's owner is
    // its own position, so it reads the same under every order.
    pub fn problem(&self, seed: u64) -> Option<problem::MipProblem> {
        let mut built = builder::Builder::new();
        let binary = column::Bounds::new(0, 1).ok()?;
        let used: Vec<Vec<core_column::Id>> = (0..self.groupings)
            .map(|grouping| {
                (0..self.groups(grouping))
                    .map(|_| built.column(binary, core_column::Integrality::Integer))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<_, _>>()
            .ok()?;
        let mut owners: Vec<Option<u32>> = vec![None; used.iter().map(Vec::len).sum()];
        let mut placed: Vec<(usize, core_column::Id)> = Vec::new();
        for position in Grouping::order(self.columns.len(), seed) {
            placed.push((
                position,
                built
                    .column(binary, core_column::Integrality::Integer)
                    .ok()?,
            ));
            owners.push(u32::try_from(position).ok());
        }
        let model = |tag: u32| core_row::Origin::Model(core_row::Tag::new(tag));
        let mut covers = Vec::new();
        let mut groups = Vec::new();
        for row in Grouping::order(usize::try_from(self.rows).ok()?, seed) {
            let row = u32::try_from(row).ok()?;
            let terms = placed
                .iter()
                .filter(|(position, _)| {
                    self.columns
                        .get(*position)
                        .is_some_and(|(covered, _)| *covered == row)
                })
                .map(|(_, column)| (*column, 1))
                .collect();
            built
                .row(terms, row::Range::Equal(1), model(Grouping::COVER))
                .ok()?;
            covers.push(Some(row));
            groups.push(None);
        }
        let group_of = |position: usize, grouping: usize| -> Option<core_column::Id> {
            let group = *self.columns.get(position)?.1.get(grouping)?;
            used.get(grouping)?
                .get(usize::try_from(group).ok()?)
                .copied()
        };
        for grouping in 0..self.groupings {
            for (position, column) in &placed {
                built
                    .row(
                        vec![(group_of(*position, grouping)?, -1), (*column, 1)],
                        row::Range::AtMost(0),
                        model(Grouping::GATE),
                    )
                    .ok()?;
                covers.push(None);
                groups.push(u32::try_from(grouping).ok());
            }
        }
        for grouping in &self.floored {
            for gate in used.get(*grouping)? {
                let members = placed
                    .iter()
                    .filter(|(position, _)| group_of(*position, *grouping) == Some(*gate))
                    .map(|(_, column)| (*column, -1));
                built
                    .row(
                        std::iter::once((*gate, 1)).chain(members).collect(),
                        row::Range::AtMost(0),
                        model(Grouping::USED),
                    )
                    .ok()?;
                covers.push(None);
                groups.push(u32::try_from(*grouping).ok());
            }
            built
                .row(
                    used.get(*grouping)?.iter().map(|gate| (*gate, 1)).collect(),
                    row::Range::AtLeast(1),
                    model(Grouping::FLOOR),
                )
                .ok()?;
            covers.push(None);
            groups.push(None);
        }
        let objective = built
            .objective(used.iter().flatten().map(|gate| (*gate, 1)).collect())
            .ok()?;
        built
            .level(level::Level::new(
                objective,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .ok()?;
        built
            .annotate(
                annotation::Key::ENTITY_OWNER,
                annotation::Target::Columns,
                owners,
            )
            .ok()?;
        built
            .annotate(annotation::Key::COVER_SET, annotation::Target::Rows, covers)
            .ok()?;
        built
            .annotate(
                annotation::Key::ENTITY_GROUP,
                annotation::Target::Rows,
                groups,
            )
            .ok()?;

        Some(built.build())
    }

    // The order the seed puts this many positions in.
    fn order(count: usize, seed: u64) -> Vec<usize> {
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by_key(|position| {
            (
                (*position as u64 + 1).wrapping_mul(seed.wrapping_mul(2_654_435_761) | 1)
                    % 1_000_003,
                *position,
            )
        });
        order
    }
}
