//! Draw tiny integer programs full of columns that are equal, or equal but for one thing, with several levels and a tie order, because merging and dominance are exact only against the whole lexicographic order and each near miss is a way to get it wrong.

use milp_simplex::{column, row};

use crate::model::column as core_column;
use crate::model::row as core_row;
use crate::model::{builder, level, objective, problem, tie};
use crate::testing::rng;

// A drawn program of at most seven integer columns with boxes from 0: one or two gates, and
// supply columns of which each after the first is, as often as not, a copy of an earlier one, whole
// or changed in one cost, its box, one row or its gate row. Rows: a cover row over the supply
// columns with a slack column, an equality; a gate row per column behind a gate, tight or loosened;
// rows over some of the columns with either side; and now and then a row lowering a gate under its
// columns. One to three levels over one to three objectives, exact, within a tolerance or within
// an amount, some with a level row; tie entries on coordinates of their own and shared, of scales
// 1, 2 and -1, and columns with none.
#[derive(Clone, Copy, Debug)]
pub struct Tied;

// A supply column as drawn: its upper bound, its cost in each objective, its gate and the gate
// row's coefficient on the gate, its coefficient in each further row, and its tie entry.
#[derive(Clone, Debug)]
struct Supply {
    upper: i64,
    costs: Vec<i64>,
    gate: Option<(usize, i64)>,
    rows: Vec<i64>,
    tie: Option<(u32, i64)>,
}

impl Tied {
    // None when the builder refuses the draw.
    pub fn draw(seed: u64) -> Option<problem::MipProblem> {
        let mut rng = rng::Rng::new(seed, 0x71ED);
        let small =
            |rng: &mut rng::Rng, lo: u64, hi: u64| i64::try_from(rng.range(lo, hi)).unwrap_or(0);
        let gates = usize::try_from(rng.range(1, 2)).unwrap_or(1);
        let count = usize::try_from(rng.range(2, 4)).unwrap_or(2);
        let objectives = usize::try_from(rng.range(1, 3)).unwrap_or(1);
        let extra = usize::try_from(rng.range(0, 2)).unwrap_or(0);
        let mut supplies: Vec<Supply> = Vec::with_capacity(count);
        for slot in 0..count {
            let fresh = Supply {
                upper: small(&mut rng, 1, 2),
                costs: (0..objectives).map(|_| small(&mut rng, 0, 3)).collect(),
                gate: match rng.range(0, 2) {
                    0 => None,
                    _ => Some((usize::try_from(rng.range(1, 2)).unwrap_or(1) % gates, 0)),
                },
                rows: (0..extra).map(|_| small(&mut rng, 0, 4) - 2).collect(),
                tie: match rng.range(0, 3) {
                    0 => None,
                    _ => Some((
                        u32::try_from(slot).unwrap_or(0),
                        [1, 1, 2, -1]
                            .get(usize::try_from(rng.range(0, 3)).unwrap_or(0))
                            .copied()
                            .unwrap_or(1),
                    )),
                },
            };
            let copied = match (slot, rng.range(0, 3)) {
                (0, _) | (_, 0) => None,
                _ => supplies
                    .get(usize::try_from(rng.range(0, 6)).unwrap_or(0) % slot)
                    .cloned(),
            };
            let Some(mut copy) = copied else {
                supplies.push(fresh);
                continue;
            };
            // A copy sits on its own coordinate, right after the last, or shares its source's.
            copy.tie = match (copy.tie, rng.range(0, 3)) {
                (Some((_, scale)), 0) => Some((u32::try_from(slot).unwrap_or(0), scale)),
                (Some((at, scale)), 1) => Some((at, scale)),
                (Some((_, _)), 2) => fresh.tie,
                (held, _) => held.map(|(_, scale)| (u32::try_from(slot).unwrap_or(0), scale)),
            };
            match rng.range(0, 9) {
                0 => {
                    let at = usize::try_from(rng.range(0, 2)).unwrap_or(0) % objectives;
                    if let Some(cost) = copy.costs.get_mut(at) {
                        *cost += small(&mut rng, 0, 2) - 1;
                    }
                }
                1 => copy.upper = fresh.upper,
                2 => {
                    if let Some(a) = copy.rows.first_mut() {
                        *a += small(&mut rng, 0, 2) - 1;
                    }
                }
                3 => copy.gate = fresh.gate,
                _ => {}
            }
            supplies.push(copy);
        }

        let mut built = builder::Builder::new();
        let column = |slot: usize| core_column::Id::new(u32::try_from(slot).unwrap_or(u32::MAX));
        // Columns: the gates, the supplies, the slack.
        for _ in 0..gates {
            built
                .column(
                    column::Bounds::new(0, 1).ok()?,
                    core_column::Integrality::Integer,
                )
                .ok()?;
        }
        for listed in &supplies {
            built
                .column(
                    column::Bounds::new(0, listed.upper).ok()?,
                    core_column::Integrality::Integer,
                )
                .ok()?;
        }
        let demand = small(&mut rng, 1, 3);
        let slack = gates + count;
        built
            .column(
                column::Bounds::new(0, demand).ok()?,
                core_column::Integrality::Integer,
            )
            .ok()?;
        let mut rows = 0_u32;
        let mut model =
            |built: &mut builder::Builder, terms: Vec<(core_column::Id, i64)>, range| {
                let named = core_row::Origin::Model(core_row::Tag::new(rows));
                rows = rows.saturating_add(1);
                built.row(terms, range, named).ok()
            };
        let cover: Vec<(core_column::Id, i64)> = (0..count)
            .map(|slot| (column(gates + slot), 1))
            .chain([(column(slack), 1)])
            .collect();
        model(&mut built, cover, row::Range::Equal(demand))?;
        for (slot, listed) in supplies.iter().enumerate() {
            let Some((gate, _)) = listed.gate else {
                continue;
            };
            // Mostly the tight form, now and then a looser or tighter coefficient or side.
            let (m, side) = match rng.range(0, 7) {
                0 => (listed.upper + 1, 0),
                1 => (1, 0),
                2 => (listed.upper, 1),
                _ => (listed.upper, 0),
            };
            model(
                &mut built,
                vec![(column(gates + slot), 1), (column(gate), -m)],
                row::Range::AtMost(side),
            )?;
        }
        for at in 0..extra {
            let terms: Vec<(core_column::Id, i64)> = supplies
                .iter()
                .enumerate()
                .filter_map(|(slot, listed)| Some((column(gates + slot), *listed.rows.get(at)?)))
                .filter(|(_, a)| *a != 0)
                .collect();
            if terms.is_empty() {
                continue;
            }
            let range = match rng.range(0, 2) {
                0 => row::Range::AtMost(small(&mut rng, 0, 3)),
                1 => row::Range::AtLeast(-small(&mut rng, 0, 3)),
                _ => row::Range::between(-small(&mut rng, 0, 2), small(&mut rng, 0, 2)).ok()?,
            };
            model(&mut built, terms, range)?;
        }
        if rng.range(0, 3) == 0 {
            let behind: Vec<(core_column::Id, i64)> = supplies
                .iter()
                .enumerate()
                .filter(|(_, listed)| listed.gate.is_some_and(|(gate, _)| gate == 0))
                .map(|(slot, _)| (column(gates + slot), -1))
                .chain([(column(0), 1)])
                .collect();
            model(&mut built, behind, row::Range::AtMost(0))?;
        }

        let mut costs: Vec<Vec<(core_column::Id, i64)>> = Vec::with_capacity(objectives);
        for at in 0..objectives {
            let opened: Vec<i64> = (0..gates).map(|_| small(&mut rng, 0, 2)).collect();
            let unmet = small(&mut rng, 2, 5);
            let terms: Vec<(core_column::Id, i64)> = opened
                .into_iter()
                .enumerate()
                .map(|(gate, c)| (column(gate), c))
                .chain(supplies.iter().enumerate().filter_map(|(slot, listed)| {
                    Some((column(gates + slot), *listed.costs.get(at)?))
                }))
                .chain([(column(slack), unmet)])
                .filter(|(_, c)| *c != 0)
                .collect();
            built.objective(terms.clone()).ok()?;
            costs.push(terms);
        }
        let levels = rng.range(1, 3);
        for slot in 0..levels {
            let over = usize::try_from(rng.range(0, 2)).unwrap_or(0) % objectives;
            let terms = costs.get(over).cloned().unwrap_or_default();
            let held = match terms.is_empty() || rng.range(0, 2) == 0 {
                true => None,
                false => built
                    .row(
                        terms,
                        row::Range::AtMost(1_000),
                        core_row::Origin::Level(level::Id::new(u32::try_from(slot).ok()?)),
                    )
                    .ok(),
            };
            let rule = match rng.range(0, 3) {
                0 => level::Rule::Tolerance {
                    numerator: 1,
                    denominator: 2,
                },
                1 => level::Rule::Absolute { amount: 1 },
                _ => level::Rule::Exact,
            };
            let position = match slot + 1 == levels {
                true => level::Position::Last,
                false => level::Position::Earlier,
            };
            built
                .level(level::Level::new(
                    objective::Id::new(u32::try_from(over).ok()?),
                    i128::from(rng.range(0, 2)),
                    Some(1),
                    rule,
                    held,
                    position,
                ))
                .ok()?;
        }
        for (slot, listed) in supplies.iter().enumerate() {
            if let Some((at, scale)) = listed.tie {
                built
                    .tie(tie::Entry::new(
                        tie::Coordinate::new(at),
                        column(gates + slot),
                        scale,
                    ))
                    .ok()?;
            }
        }

        Some(built.build())
    }
}
