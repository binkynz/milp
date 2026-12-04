//! A lazy family that forbids a set of a group of binaries and owns nothing, because a dynamic term's contract must hold for a pure veto as for a charge, and the two share no shape.

use milp_simplex::row as engine_row;

use crate::control::{tally, work};
use crate::model::{column, row};
use crate::space::lazy as contract;
use crate::space::point;
use crate::testing::rng;

// A veto on a group of binary columns: the forbidden set F, as a mask with the group's first
// column its lowest bit, is refused exactly (`Exact`, cut off by D_F(x) ≥ 1, the distance from F)
// or with every set holding it (`Superset`, cut off by Σ over F of (1 − x) ≥ 1). No column is
// owned, so a rejected point has no completion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Veto {
    id: contract::Id,
    group: Vec<column::Id>,
    forbidden: usize,
    reach: Reach,
}

impl Veto {
    // None for a forbidden set past the group, or an empty one refused with every superset,
    // which would refuse every point.
    pub fn new(
        id: contract::Id,
        group: Vec<column::Id>,
        forbidden: usize,
        reach: Reach,
    ) -> Option<Veto> {
        let sets = 1_usize.checked_shl(u32::try_from(group.len()).ok()?)?;
        if forbidden >= sets || (forbidden == 0 && reach == Reach::Superset) {
            return None;
        }

        Some(Veto {
            id,
            group,
            forbidden,
            reach,
        })
    }

    // A forbidden set drawn from the seed, nonempty under `Superset`.
    pub fn draw(
        id: contract::Id,
        group: Vec<column::Id>,
        (seed, reach): (u64, Reach),
    ) -> Option<Veto> {
        let mut rng = rng::Rng::new(seed, 0x0E70_0000 ^ u64::from(id.get()));
        let sets = 1_u64.checked_shl(u32::try_from(group.len()).ok()?)?;
        let least = match reach {
            Reach::Exact => 0,
            Reach::Superset => 1,
        };
        let forbidden = usize::try_from(rng.range(least, sets.checked_sub(1)?)).ok()?;

        Veto::new(id, group, forbidden, reach)
    }

    pub fn group(&self) -> &[column::Id] {
        &self.group
    }

    // Whether the point's set of the group is refused; a point off the group's boxes is not.
    pub fn forbids(&self, point: &point::Point) -> bool {
        self.set(point).is_some_and(|set| match self.reach {
            Reach::Exact => set == self.forbidden,
            Reach::Superset => set & self.forbidden == self.forbidden,
        })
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

    // −Σ_F x + Σ_off x ≥ 1 − |F|, the terms off F only for `Exact`.
    fn row(&self) -> row::Row {
        let terms: Vec<(column::Id, i64)> = self
            .group
            .iter()
            .enumerate()
            .filter_map(
                |(bit, column)| match (self.forbidden & (1 << bit) != 0, self.reach) {
                    (true, _) => Some((*column, -1)),
                    (false, Reach::Exact) => Some((*column, 1)),
                    (false, Reach::Superset) => None,
                },
            )
            .collect();
        let inside = i64::from(self.forbidden.count_ones());

        row::Row::new(
            terms,
            engine_row::Range::AtLeast(1 - inside),
            row::Origin::Model(row::Tag::new(self.id.get())),
        )
    }
}

impl contract::LazyFamily for Veto {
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
        &[]
    }

    fn check(&self, point: &point::Point, meter: &mut work::Meter) -> contract::Verdict {
        let entries = u64::try_from(self.group.len()).unwrap_or(u64::MAX);
        meter.charge(
            work::Units::new(entries.saturating_add(1)),
            tally::Tally::lazy(tally::Lazy { checks: 0, entries }),
        );
        match self.forbids(point) {
            false => contract::Verdict::Holds,
            true => contract::Verdict::Violated {
                rows: vec![self.row()],
            },
        }
    }

    fn complete(&self, _: &point::Point, _: &mut work::Meter) -> Option<point::Point> {
        None
    }

    fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {}

    fn locks(&self, _: column::Id) -> Option<contract::Locks> {
        Some(contract::Locks::new(1, 1))
    }
}

// Which sets a veto refuses: its forbidden set alone, or every set that holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reach {
    Exact,
    Superset,
}
