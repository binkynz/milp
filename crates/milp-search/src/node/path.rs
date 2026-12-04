//! Two-width branch-and-bound node decision paths and iterators.

use milp_core::lp::{change, column, formulation, trail};
use milp_core::space::{self, fixing};
use milp_simplex::bound;

/// Ordered sequence of branching and narrowing decisions from a level root to a node.
///
/// Binary `0`/`1` branchings are stored in narrow form (column plus direction mark); all other
/// bounds and narrowings are stored in wide form. Decision depths are derived from the count of
/// branchings preceding each entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Path {
    marks: Vec<Mark>,
    columns: Vec<column::Id>,
    wides: Vec<Wide>,
}

impl Path {
    // The widest column a narrow entry names: thirty bits, as its packed form holds.
    const NARROW_COLUMNS: u32 = 1 << 30;

    /// Returns a child path extending `self` with one branching `change`.
    pub fn branched(&self, change: change::Change) -> Path {
        let narrow = match (change.side(), change.value()) {
            (bound::Side::Lower, 1) => Some(Mark::Raised),
            (bound::Side::Upper, 0) => Some(Mark::Lowered),
            _ => None,
        }
        .filter(|_| change.column().column().get() < Path::NARROW_COLUMNS);

        match narrow {
            Some(mark) => Path {
                marks: self.marks.iter().copied().chain([mark]).collect(),
                columns: self
                    .columns
                    .iter()
                    .copied()
                    .chain([change.column()])
                    .collect(),
                wides: self.wides.clone(),
            },
            None => self.widened([Wide::new(change, trail::Reason::Branch, Kind::Branching)]),
        }
    }

    /// Returns a path extending `self` with narrowing `changes` attributed to `reason`.
    pub fn narrowed(&self, changes: &[change::Change], reason: trail::Reason) -> Path {
        self.widened(
            changes
                .iter()
                .map(|change| Wide::new(*change, reason, Kind::Narrowing)),
        )
    }

    /// Iterates over every decision on this path from the level root in order.
    pub fn decisions(&self) -> Decisions<'_> {
        Decisions::new(self, 0)
    }

    /// Iterates over the last `count` decisions on this path, each with its derived depth.
    pub fn last(&self, count: usize) -> Decisions<'_> {
        Decisions::new(self, self.marks.len().saturating_sub(count))
    }

    /// Total number of decisions (narrow and wide) stored on this path.
    pub fn len(&self) -> usize {
        self.marks.len()
    }

    /// Returns `true` when this path contains no decisions (i.e. the level root).
    pub fn is_empty(&self) -> bool {
        self.marks.is_empty()
    }

    /// Returns `(narrow_count, wide_count)` for footprint accounting.
    pub fn widths(&self) -> (usize, usize) {
        (self.columns.len(), self.wides.len())
    }

    /// Number of branching entries on this path, equal to the node's depth below the level root.
    pub fn branchings(&self) -> usize {
        self.columns.len().saturating_add(
            self.wides
                .iter()
                .filter(|wide| wide.kind() == Kind::Branching)
                .count(),
        )
    }

    /// Iterates over the raw bound changes on this path in order.
    pub fn changes(&self) -> impl Iterator<Item = change::Change> + '_ {
        self.decisions().map(|decision| decision.change())
    }

    pub(crate) fn marks(&self) -> &[Mark] {
        &self.marks
    }

    pub(crate) fn columns(&self) -> &[column::Id] {
        &self.columns
    }

    pub(crate) fn wides(&self) -> &[Wide] {
        &self.wides
    }

    fn widened(&self, wides: impl IntoIterator<Item = Wide>) -> Path {
        let wides: Vec<Wide> = self.wides.iter().copied().chain(wides).collect();
        let added = wides.len().saturating_sub(self.wides.len());

        Path {
            marks: self
                .marks
                .iter()
                .copied()
                .chain(std::iter::repeat_n(Mark::Wide, added))
                .collect(),
            columns: self.columns.clone(),
            wides,
        }
    }
}

/// One decoded bound decision on a node's path with its trail reason and depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    change: change::Change,
    reason: trail::Reason,
    depth: u32,
}

impl Decision {
    /// Creates a decision pairing `change`, `reason`, and `depth`.
    pub fn new(change: change::Change, reason: trail::Reason, depth: u32) -> Decision {
        Decision {
            change,
            reason,
            depth,
        }
    }

    /// Translates shared `fixings` starting at index `from` into root-depth decisions in
    /// `formulation`'s column space.
    ///
    /// Returns `None` if an inward-mapped fixing names a column missing from `formulation`.
    pub fn fixings(
        fixings: fixing::View<'_>,
        from: usize,
        space: &impl space::Space,
        formulation: &formulation::Formulation,
    ) -> Option<Vec<Decision>> {
        fixings
            .fixings()
            .iter()
            .enumerate()
            .skip(from)
            .filter_map(|(place, fixing)| Some((place, space.inward(fixing.change())?)))
            .map(|(place, listed)| {
                Some(Decision::new(
                    change::Change::of(formulation, listed)?,
                    trail::Reason::Fixing(trail::FixingRef::new(place)),
                    0,
                ))
            })
            .collect()
    }

    /// The bound tightening applied by this decision.
    pub fn change(&self) -> change::Change {
        self.change
    }

    /// The trail reason recorded when this decision is applied.
    pub fn reason(&self) -> trail::Reason {
        self.reason
    }

    /// Tree depth at which this decision was introduced.
    pub fn depth(&self) -> u32 {
        self.depth
    }
}

/// Exact-size iterator decoding a [`Path`] suffix into [`Decision`] items with derived depths.
#[derive(Clone, Debug)]
pub struct Decisions<'p> {
    path: &'p Path,
    at: usize,
    narrow: usize,
    wide: usize,
    depth: u32,
}

impl<'p> Decisions<'p> {
    pub(crate) fn new(path: &'p Path, from: usize) -> Decisions<'p> {
        let mut decisions = Decisions {
            path,
            at: 0,
            narrow: 0,
            wide: 0,
            depth: 0,
        };
        while decisions.at < from && decisions.next().is_some() {}

        decisions
    }
}

impl Iterator for Decisions<'_> {
    type Item = Decision;

    fn next(&mut self) -> Option<Decision> {
        let mark = *self.path.marks().get(self.at)?;
        self.at += 1;
        let narrow = |side, value| {
            self.path
                .columns()
                .get(self.narrow)
                .map(|column| change::Change::new(*column, side, value))
        };
        let (change, reason, branching) = match mark {
            Mark::Raised => (narrow(bound::Side::Lower, 1)?, trail::Reason::Branch, true),
            Mark::Lowered => (narrow(bound::Side::Upper, 0)?, trail::Reason::Branch, true),
            Mark::Wide => {
                let wide = self.path.wides().get(self.wide)?;
                (wide.change(), wide.reason(), wide.kind() == Kind::Branching)
            }
        };
        match mark {
            Mark::Wide => self.wide += 1,
            Mark::Raised | Mark::Lowered => self.narrow += 1,
        }
        if branching {
            self.depth = self.depth.saturating_add(1);
        }

        Some(Decision::new(change, reason, self.depth))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.path.marks().len().saturating_sub(self.at);
        (left, Some(left))
    }
}

impl ExactSizeIterator for Decisions<'_> {}

/// Discriminant for one slot in a [`Path`]'s compact entry list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// Narrow branching fixing a column's lower bound to `1`.
    Raised,
    /// Narrow branching fixing a column's upper bound to `0`.
    Lowered,
    /// Full [`Wide`] entry stored in the path's wide buffer.
    Wide,
}

/// Full-width path entry storing an arbitrary bound change, trail reason, and entry [`Kind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wide {
    change: change::Change,
    reason: trail::Reason,
    kind: Kind,
}

/// Whether a [`Wide`] path entry introduces a new branching depth or narrows the current node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Branching decision that increments node depth by one.
    Branching,
    /// Narrowing bound (e.g. reduced-cost or probing fixing) at the current node's depth.
    Narrowing,
}

impl Wide {
    /// Creates a wide path entry from `change`, `reason`, and `kind`.
    pub fn new(change: change::Change, reason: trail::Reason, kind: Kind) -> Wide {
        Wide {
            change,
            reason,
            kind,
        }
    }

    /// The bound tightening stored in this entry.
    pub fn change(&self) -> change::Change {
        self.change
    }

    /// The trail reason recorded when replaying this entry.
    pub fn reason(&self) -> trail::Reason {
        self.reason
    }

    /// Whether this entry is a branching or a narrowing.
    pub fn kind(&self) -> Kind {
        self.kind
    }
}

#[cfg(test)]
mod tests {
    use milp_core::cut;
    use milp_core::lp::column as lp_column;
    use milp_core::lp::{change, trail};
    use milp_core::model::{level, row};
    use milp_core::testing::columns;
    use milp_simplex::{bound, column};

    use crate::node::path;

    fn column(slot: u32) -> lp_column::Id {
        lp_column::Id::new(
            columns::Columns::new(column::Bounds::new(0, 3).unwrap())
                .at(slot)
                .unwrap(),
        )
    }

    // Every reason a path entry can carry but the engine's appended rows, whose ids only the engine
    // makes; the wide form keeps a reason whole, so that one round-trips as these do.
    fn reasons(draw: u64) -> trail::Reason {
        let place = usize::try_from(draw % 1000).unwrap();
        let small = u32::try_from(draw % 1000).unwrap();
        match draw % 10 {
            0 => trail::Reason::Branch,
            1 => trail::Reason::Model(row::Id::new(small)),
            2 => trail::Reason::Pool(cut::RowRef::Pool(cut::PoolRef::new(small))),
            3 => trail::Reason::Pool(cut::RowRef::Local(cut::LocalRef::new(small))),
            4 => trail::Reason::Pool(cut::RowRef::Conflict(cut::ConflictRef::new(small))),
            5 => trail::Reason::Cap(level::Id::new(small)),
            6 => trail::Reason::Fixing(trail::FixingRef::new(place)),
            7 => trail::Reason::ReducedCost(level::Id::new(small)),
            8 => trail::Reason::Objective(level::Id::new(small)),
            _ => trail::Reason::Clique(trail::CliqueRef::new(place)),
        }
    }

    // A drawn change: a 0/1 setting, or any bound on either side.
    fn change(draw: u64) -> change::Change {
        let slot = u32::try_from(draw % 97).unwrap();
        let value = i64::try_from(draw % 7).unwrap() - 3;
        match (draw / 97) % 4 {
            0 => change::Change::new(column(slot), bound::Side::Lower, 1),
            1 => change::Change::new(column(slot), bound::Side::Upper, 0),
            2 => change::Change::new(column(slot), bound::Side::Lower, value),
            _ => change::Change::new(column(slot), bound::Side::Upper, value),
        }
    }

    // Every drawn chain of branchings and narrowings decodes to the decisions as made, each at the
    // depth of the node that made it, a branching one deeper than its parent; its last entries decode
    // as the same tail; and the narrow entries are exactly the branchings that set a column to 0 or 1.
    #[test]
    fn a_drawn_path_decodes_to_its_decisions_each_at_its_depth() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state >> 17
        };
        for _ in 0..200 {
            let mut path = path::Path::default();
            let mut made: Vec<path::Decision> = Vec::new();
            let mut depth = 0_u32;
            let mut own = 0;
            for _ in 0..(draw() % 40) {
                match draw() % 3 {
                    0 => {
                        let changes: Vec<change::Change> =
                            (0..draw() % 3).map(|_| change(draw())).collect();
                        let reason = reasons(draw());
                        path = path.narrowed(&changes, reason);
                        made.extend(
                            changes
                                .iter()
                                .map(|change| path::Decision::new(*change, reason, depth)),
                        );
                        own += changes.len();
                    }
                    _ => {
                        let branching = change(draw());
                        depth += 1;
                        path = path.branched(branching);
                        made.push(path::Decision::new(branching, trail::Reason::Branch, depth));
                        own = 1;
                    }
                }
            }

            assert_eq!(path.decisions().collect::<Vec<_>>(), made);
            assert_eq!(path.decisions().len(), made.len());
            assert_eq!(
                path.last(own).collect::<Vec<_>>(),
                made.get(made.len() - own..).unwrap().to_vec()
            );
            assert_eq!(path.branchings(), usize::try_from(depth).unwrap());
            let narrow = made
                .iter()
                .filter(|decision| {
                    decision.reason() == trail::Reason::Branch
                        && matches!(
                            (decision.change().side(), decision.change().value()),
                            (bound::Side::Lower, 1) | (bound::Side::Upper, 0)
                        )
                })
                .count();
            let narrowed_branch = path
                .wides()
                .iter()
                .filter(|wide| {
                    wide.kind() == path::Kind::Narrowing
                        && wide.reason() == trail::Reason::Branch
                        && matches!(
                            (wide.change().side(), wide.change().value()),
                            (bound::Side::Lower, 1) | (bound::Side::Upper, 0)
                        )
                })
                .count();
            assert_eq!(path.widths().0, narrow - narrowed_branch);
            assert_eq!(path.widths().0 + path.widths().1, made.len());
        }
    }

    // An implication's reason round-trips too.
    #[test]
    fn an_implication_narrowing_round_trips() {
        let reason = trail::Reason::Implication(trail::ImplicationRef::new(5));
        let changes = [change::Change::new(column(3), bound::Side::Upper, 0)];
        let path = path::Path::default()
            .branched(change::Change::new(column(1), bound::Side::Lower, 1))
            .narrowed(&changes, reason);

        assert_eq!(
            path.decisions().collect::<Vec<_>>(),
            vec![
                path::Decision::new(
                    change::Change::new(column(1), bound::Side::Lower, 1),
                    trail::Reason::Branch,
                    1
                ),
                path::Decision::new(changes[0], reason, 1),
            ]
        );
        assert_eq!(path.widths(), (1, 1));
    }
}
