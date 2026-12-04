//! A lazy family that prices a group of binaries by a table the solver can only call, because a dynamic term's contract must be tested against enumeration on terms no row states.

use milp_simplex::row as engine_row;

use crate::control::{tally, work};
use crate::model::{column, row};
use crate::space::lazy as contract;
use crate::space::point;
use crate::testing::rng;

// A charge on a group of binary columns: the owned column `owned` must be at least the table's
// value at the set of the group at one, the table indexed by that set as a mask, the group's
// first column its lowest bit. Every value is at least zero and the empty set's is zero, so the
// owned column's lower bound of zero is the least charge of any set. A point that understates
// the charge is cut off by the exact-set row s ≥ C − C·D_S(x), with D_S the distance of x from
// the set S: Σ over S of (1 − x) plus Σ off S of x, which is C at S and at most zero elsewhere.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Charge {
    id: contract::Id,
    group: Vec<column::Id>,
    owned: [column::Id; 1],
    table: Vec<i64>,
}

impl Charge {
    // None when the table does not give one value per set of the group, gives the empty set
    // anything but zero, or a value below zero.
    pub fn new(
        id: contract::Id,
        group: Vec<column::Id>,
        owned: column::Id,
        table: Vec<i64>,
    ) -> Option<Charge> {
        let sets = 1_usize.checked_shl(u32::try_from(group.len()).ok()?)?;
        if table.len() != sets || table.first() != Some(&0) || table.iter().any(|value| *value < 0)
        {
            return None;
        }

        Some(Charge {
            id,
            group,
            owned: [owned],
            table,
        })
    }

    // A table drawn from the seed, every value in 0..=`most`, the empty set's zero; under
    // `Monotone` each set's value is raised to the largest of its subsets', so a larger set never
    // costs less.
    pub fn draw(
        id: contract::Id,
        group: Vec<column::Id>,
        owned: column::Id,
        (seed, most, shape): (u64, u64, Shape),
    ) -> Option<Charge> {
        let mut rng = rng::Rng::new(seed, 0xC4A2_6E00 ^ u64::from(id.get()));
        let sets = 1_usize.checked_shl(u32::try_from(group.len()).ok()?)?;
        let mut table: Vec<i64> = (0..sets)
            .map(|set| match set {
                0 => Some(0),
                _ => i64::try_from(rng.range(0, most)).ok(),
            })
            .collect::<Option<Vec<i64>>>()?;
        if shape == Shape::Monotone {
            for set in 0..sets {
                let most = (0..group.len())
                    .filter(|bit| set & (1 << bit) != 0)
                    .filter_map(|bit| table.get(set & !(1 << bit)).copied())
                    .max()
                    .unwrap_or(0);
                if let Some(value) = table.get_mut(set) {
                    *value = (*value).max(most);
                }
            }
        }

        Charge::new(id, group, owned, table)
    }

    pub fn group(&self) -> &[column::Id] {
        &self.group
    }

    pub fn owned_column(&self) -> column::Id {
        self.owned[0]
    }

    // The largest value of the table: a box the owned column needs to hold every charge.
    pub fn most(&self) -> i64 {
        self.table.iter().copied().max().unwrap_or(0)
    }

    // The charge at the point's set of the group; none where a group column is off its box.
    pub fn charge(&self, point: &point::Point) -> Option<i64> {
        let set = self.set(point)?;

        self.table.get(set).copied()
    }

    fn set(&self, point: &point::Point) -> Option<usize> {
        self.group
            .iter()
            .enumerate()
            .try_fold(0_usize, |set, (bit, column)| {
                match point.value(*column)? {
                    0 => Some(set),
                    1 => Some(set | (1 << bit)),
                    _ => None,
                }
            })
    }

    // s − C·Σ_S x + C·Σ_off x ≥ C − C·|S|.
    fn row(&self, set: usize, charge: i64) -> Option<row::Row> {
        let mut terms: Vec<(column::Id, i64)> = self
            .group
            .iter()
            .enumerate()
            .filter(|_| charge != 0)
            .map(|(bit, column)| match set & (1 << bit) != 0 {
                true => (*column, -charge),
                false => (*column, charge),
            })
            .chain([(self.owned[0], 1)])
            .collect();
        terms.sort_by_key(|(column, _)| *column);
        let inside = i64::from(set.count_ones());
        let side = charge.checked_sub(charge.checked_mul(inside)?)?;

        Some(row::Row::new(
            terms,
            engine_row::Range::AtLeast(side),
            row::Origin::Model(row::Tag::new(self.id.get())),
        ))
    }

    fn read(&self, meter: &mut work::Meter) {
        let entries = u64::try_from(self.group.len()).unwrap_or(u64::MAX);
        meter.charge(
            work::Units::new(entries.saturating_add(1)),
            tally::Tally::lazy(tally::Lazy { checks: 0, entries }),
        );
    }
}

impl contract::LazyFamily for Charge {
    fn id(&self) -> contract::Id {
        self.id
    }

    fn capabilities(&self) -> contract::Capabilities {
        contract::Capabilities::IntegralOnly
    }

    fn support(&self) -> &[column::Id] {
        &self.group
    }

    fn owned(&self) -> &[column::Id] {
        &self.owned
    }

    fn check(&self, point: &point::Point, meter: &mut work::Meter) -> contract::Verdict {
        self.read(meter);
        let Some(set) = self.set(point) else {
            return contract::Verdict::Holds;
        };
        let charge = self.table.get(set).copied().unwrap_or(0);
        let paid = point.value(self.owned[0]).unwrap_or(i64::MIN);
        if paid >= charge {
            return contract::Verdict::Holds;
        }

        contract::Verdict::Violated {
            rows: self.row(set, charge).into_iter().collect(),
        }
    }

    fn complete(&self, point: &point::Point, meter: &mut work::Meter) -> Option<point::Point> {
        self.read(meter);
        let charge = self.charge(point)?;
        let mut values = point.values().to_vec();
        *values.get_mut(self.owned[0].slot())? = charge;

        Some(point::Point::new(values))
    }

    fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {}

    // Every row reads the group both ways and presses the owned column up.
    fn locks(&self, column: column::Id) -> Option<contract::Locks> {
        match column == self.owned[0] {
            true => Some(contract::Locks::new(1, 0)),
            false => Some(contract::Locks::new(1, 1)),
        }
    }
}

// How a drawn table prices larger sets: never less than a subset (monotone), or anyhow.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    Monotone,
    Adversarial,
}
