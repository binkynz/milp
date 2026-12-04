//! Decide whether a node whose bound equals the incumbent can hold a point that wins the tie order, by a coordinate walk over its integer box, so a tied node is pruned only when it provably holds no point that wins the tie.

use milp_core::lp::{column, domain, formulation};
use milp_core::model::{column as core_column, tie};
use milp_core::space::solution;

use crate::branch;

// Whether a node whose bound equals the incumbent's value can hold a point that wins the tie
// order. The coordinates are walked in the order the rank compares them, each by the least and
// the most its amount takes over the node's boxes, summed over its entries: a most below the
// incumbent's amount prunes, a most above it stops the walk, and a most equal to it continues on
// the completions that reach it. A walk that ends prunes. A coordinate the walk cannot read, a
// box missing, a continuous entry, a sum overflowing or a slot the rank does not hold, stops it
// without pruning.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Test<'a> {
    domain: &'a domain::Domain,
}

impl<'a> Test<'a> {
    pub(crate) fn new(domain: &'a domain::Domain) -> Test<'a> {
        Test { domain }
    }

    pub(crate) fn verdict(&self, coordinates: impl IntoIterator<Item = Coordinate>) -> Verdict {
        let mut first: Option<branch::Candidate> = None;

        for coordinate in coordinates {
            let Some(wanted) = coordinate.wanted().map(i128::from) else {
                return Verdict::Open(first);
            };
            let Some((least, most)) = coordinate.span(self.domain) else {
                return Verdict::Open(first);
            };

            if most < wanted {
                return Verdict::Prune;
            }
            if most > wanted {
                let here = match least <= wanted {
                    true => coordinate.parting(self.domain, least, wanted),
                    false => None,
                };
                return Verdict::Open(first.or(here));
            }
            if least < wanted && first.is_none() {
                first = coordinate.raising(self.domain);
            }
        }

        Verdict::Prune
    }
}

// One coordinate of the tie order: the incumbent's amount there, if its rank holds the
// coordinate, and every entry of the coordinate, or none when some entry's column is not one the
// node LP holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Coordinate {
    wanted: Option<i64>,
    shares: Option<Vec<Share>>,
}

impl Coordinate {
    pub(crate) fn new(wanted: Option<i64>, shares: Option<Vec<Share>>) -> Coordinate {
        Coordinate { wanted, shares }
    }

    pub(crate) fn wanted(&self) -> Option<i64> {
        self.wanted
    }

    // The least and the most the coordinate's amount takes over the node's boxes: the sum of
    // its entries' spans, or none when a box cannot be read, an entry is continuous or the sum
    // overflows.
    pub(crate) fn span(&self, domain: &domain::Domain) -> Option<(i128, i128)> {
        self.shares
            .as_ref()?
            .iter()
            .try_fold((0i128, 0i128), |(least, most), share| {
                let (low, high) = share.span(domain)?;
                Some((least.checked_add(low)?, most.checked_add(high)?))
            })
    }

    // The split that keeps the completions reaching the coordinate's most apart from the rest,
    // when the most equals the incumbent's amount: the first entry a split changes, at the end of
    // its box that gives the most.
    pub(crate) fn raising(&self, domain: &domain::Domain) -> Option<branch::Candidate> {
        self.shares.as_ref()?.iter().find_map(|share| {
            let interval = share.splittable(domain)?;
            let below = match share.scale() > 0 {
                true => interval.upper() - 1,
                false => interval.lower(),
            };
            Some(branch::Candidate::new(share.column(), below))
        })
    }

    // The split that puts the completions passing the incumbent's amount on one side, when the
    // amount ranges over it: on the first entry a split changes, at the value where its share
    // passes what the incumbent's amount leaves it with every other entry at its least.
    pub(crate) fn parting(
        &self,
        domain: &domain::Domain,
        least: i128,
        wanted: i128,
    ) -> Option<branch::Candidate> {
        self.shares.as_ref()?.iter().find_map(|share| {
            let interval = share.splittable(domain)?;
            let (low, _) = share.span(domain)?;
            let left = wanted.checked_sub(least.checked_sub(low)?)?;
            let scale = i128::from(share.scale());
            // A positive scale passes `left` above floor(left / scale); a negative one below
            // ceil(left / scale), so at most one less than that.
            let below = match scale > 0 {
                true => left.div_euclid(scale),
                false => -(left.div_euclid(-scale)) - 1,
            };
            let below = below.clamp(
                i128::from(interval.lower()),
                i128::from(interval.upper()) - 1,
            );
            Some(branch::Candidate::new(
                share.column(),
                i64::try_from(below).ok()?,
            ))
        })
    }
}

// The tie order's coordinates against a rank, in the order the rank compares them: every slot
// from the first up to the last an entry names, each with the rank's amount there and all the
// entries naming it, wherever they stand in the problem's order.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Order<'a> {
    formulation: &'a formulation::Formulation,
    rank: &'a solution::Rank,
}

impl<'a> Order<'a> {
    pub(crate) fn new(
        formulation: &'a formulation::Formulation,
        rank: &'a solution::Rank,
    ) -> Order<'a> {
        Order { formulation, rank }
    }

    pub(crate) fn coordinates(self) -> impl Iterator<Item = Coordinate> + 'a {
        let mut entries: Vec<&'a tie::Entry> =
            self.formulation.problem().tie().entries().iter().collect();
        // A stable sort, so a coordinate's entries keep their order and entries already in
        // order cost one pass.
        entries.sort_by_key(|entry| entry.coordinate());
        let slots = entries
            .last()
            .map_or(0, |entry| u64::from(entry.coordinate().get()) + 1);
        let mut start = 0;

        (0..slots).map(move |slot| {
            let end = start
                + entries
                    .get(start..)
                    .unwrap_or_default()
                    .iter()
                    .take_while(|entry| u64::from(entry.coordinate().get()) == slot)
                    .count();
            let named = entries.get(start..end).unwrap_or_default();
            start = end;
            let wanted = usize::try_from(slot)
                .ok()
                .and_then(|slot| self.rank.tie().get(slot).copied());

            Coordinate::new(wanted, self.shares(named))
        })
    }

    // The coordinate's entries as the node LP holds them, or none when one names a column it
    // does not hold.
    fn shares(&self, named: &[&tie::Entry]) -> Option<Vec<Share>> {
        named
            .iter()
            .map(|entry| {
                let column = self.formulation.column(entry.column())?;
                let integrality = self
                    .formulation
                    .problem()
                    .columns()
                    .get(entry.column())?
                    .integrality();

                Some(Share::new(column, entry.scale(), integrality))
            })
            .collect()
    }
}

// One entry of a tie coordinate as the node LP holds it: the column, the units one unit of it
// stands for at the coordinate, and whether it takes integer values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Share {
    column: column::Id,
    scale: i64,
    integrality: core_column::Integrality,
}

impl Share {
    pub(crate) fn new(
        column: column::Id,
        scale: i64,
        integrality: core_column::Integrality,
    ) -> Share {
        Share {
            column,
            scale,
            integrality,
        }
    }

    pub(crate) fn column(&self) -> column::Id {
        self.column
    }

    pub(crate) fn scale(&self) -> i64 {
        self.scale
    }

    // The least and the most units the share takes over the column's box: a negative scale
    // reaches its most at the lower bound. None on a continuous column, whose value a rank's
    // integer amounts cannot hold and an integer split cannot part; the formulation refuses
    // such an entry, so this only keeps the walk from reading one.
    pub(crate) fn span(&self, domain: &domain::Domain) -> Option<(i128, i128)> {
        if self.integrality != core_column::Integrality::Integer {
            return None;
        }
        let interval = domain.of(self.column)?;
        let scale = i128::from(self.scale);
        let lower = scale * i128::from(interval.lower());
        let upper = scale * i128::from(interval.upper());

        Some((lower.min(upper), lower.max(upper)))
    }

    // The column's box when a split of it changes the share: an integer column whose box holds
    // more than one value, with a scale that is not zero.
    pub(crate) fn splittable(&self, domain: &domain::Domain) -> Option<domain::Interval> {
        let interval = domain.of(self.column)?;
        let splits = self.integrality == core_column::Integrality::Integer
            && self.scale != 0
            && !domain.settled(self.column);

        splits.then_some(interval)
    }
}

// The tie test's answer: no completion of the node can outrank the incumbent, or one might,
// with the branching that separates the coordinate where it would.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Prune,
    Open(Option<branch::Candidate>),
}

#[cfg(test)]
mod tests {
    use milp_core::lp::column as lp_column;
    use milp_core::lp::domain;
    use milp_core::model::column as core_column;
    use milp_core::testing::columns;
    use milp_simplex::column;

    use crate::branch;
    use crate::tree::tie;

    fn column(slot: u32) -> lp_column::Id {
        lp_column::Id::new(
            columns::Columns::new(column::Bounds::new(0, 3).unwrap())
                .at(slot)
                .unwrap(),
        )
    }

    fn domain(boxes: &[(i64, i64)]) -> domain::Domain {
        domain::Domain::new(
            boxes
                .iter()
                .map(|(lower, upper)| domain::Interval::new(*lower, *upper))
                .collect(),
        )
    }

    fn integer(slot: u32, scale: i64) -> tie::Share {
        tie::Share::new(column(slot), scale, core_column::Integrality::Integer)
    }

    fn at(wanted: i64, shares: Vec<tie::Share>) -> tie::Coordinate {
        tie::Coordinate::new(Some(wanted), Some(shares))
    }

    fn verdict(boxes: &[(i64, i64)], coordinates: Vec<tie::Coordinate>) -> tie::Verdict {
        tie::Test::new(&domain(boxes)).verdict(coordinates)
    }

    #[test]
    fn a_negative_scale_reaches_its_most_at_the_lower_bound() {
        let open = verdict(&[(0, 1)], vec![at(-1, vec![integer(0, -1)])]);

        assert_eq!(
            open,
            tie::Verdict::Open(Some(branch::Candidate::new(column(0), 0)))
        );
    }

    #[test]
    fn entries_of_one_coordinate_are_summed() {
        let open = verdict(
            &[(0, 1), (0, 1)],
            vec![at(1, vec![integer(0, 1), integer(1, 1)])],
        );

        assert_eq!(
            open,
            tie::Verdict::Open(Some(branch::Candidate::new(column(0), 0)))
        );
    }

    // One entry with a positive scale per coordinate: an amount fixed at the incumbent's continues,
    // one reaching it from below is split at the top of its box, and one above it is split where it
    // passes the incumbent's amount.
    #[test]
    fn a_single_positive_entry_splits_as_before() {
        let boxes = [(2, 2), (0, 3), (0, 5)];
        let open = verdict(
            &boxes,
            vec![
                at(4, vec![integer(0, 2)]),
                at(6, vec![integer(1, 2)]),
                at(7, vec![integer(2, 3)]),
            ],
        );
        let parted = verdict(&boxes, vec![at(7, vec![integer(2, 3)])]);

        assert_eq!(
            open,
            tie::Verdict::Open(Some(branch::Candidate::new(column(1), 2)))
        );
        assert_eq!(
            parted,
            tie::Verdict::Open(Some(branch::Candidate::new(column(2), 2)))
        );
        assert_eq!(
            verdict(&boxes, vec![at(7, vec![integer(1, 2)])]),
            tie::Verdict::Prune
        );
        assert_eq!(
            verdict(&boxes, vec![at(6, vec![integer(1, 2)])]),
            tie::Verdict::Prune
        );
    }

    #[test]
    fn a_negative_scale_splits_where_its_share_passes_the_incumbent() {
        // -2x over x in [0, 5] passes -5 for x <= 2.
        let open = verdict(&[(0, 5)], vec![at(-5, vec![integer(0, -2)])]);

        assert_eq!(
            open,
            tie::Verdict::Open(Some(branch::Candidate::new(column(0), 2)))
        );
    }

    #[test]
    fn a_walk_it_cannot_read_stops_without_pruning() {
        let boxes = [(0, 1), (i64::MIN, i64::MAX)];
        let reached = at(1, vec![integer(0, 1)]);
        let held = Some(branch::Candidate::new(column(0), 0));
        let unread = [
            tie::Coordinate::new(None, Some(vec![integer(0, 1)])),
            tie::Coordinate::new(Some(0), None),
            at(0, vec![integer(5, 1)]),
            at(0, vec![integer(1, i64::MAX); 3]),
        ];

        for coordinate in unread {
            assert_eq!(
                verdict(&boxes, vec![reached.clone(), coordinate.clone()]),
                tie::Verdict::Open(held),
                "{coordinate:?}"
            );
        }
    }

    // A rank's amounts are integers and an integer split would drop a continuous column's values
    // between its two sides, so a continuous entry is a coordinate the walk cannot read: it stops
    // without pruning, with the candidate it already holds.
    #[test]
    fn a_continuous_entry_is_not_read() {
        let continuous = tie::Share::new(column(0), 1, core_column::Integrality::Continuous);
        let reached = at(1, vec![integer(1, 1)]);
        let held = Some(branch::Candidate::new(column(1), 0));

        assert_eq!(
            verdict(&[(0, 1)], vec![at(0, vec![continuous])]),
            tie::Verdict::Open(None)
        );
        assert_eq!(
            verdict(
                &[(0, 4), (0, 1)],
                vec![reached, at(2, vec![continuous, integer(1, 1)])]
            ),
            tie::Verdict::Open(held)
        );
    }
}
