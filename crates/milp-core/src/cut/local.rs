//! Per-level store of subtree-valid node cuts kept separate from the global cut pool.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::cut;
use crate::cut::pool;
use crate::cut::pool::row as pool_row;
use crate::lp;
use crate::space::{node, validity};

/// Level-scoped store of cuts valid only below specific branch-and-bound tree nodes.
///
/// Deduplicates identical cuts proved in disjoint subtrees under one primitive direction key,
/// recording each proving node so a row is attached whenever the search visits any listed subtree.
#[derive(Clone, Debug, Default)]
pub struct Local {
    rows: Vec<LocalRow>,
    directions: BTreeMap<pool::DirectionKey, Vec<cut::LocalRef>>,
    limit: u64,
    counts: Counts,
}

impl Local {
    /// Creates an empty local store allowing at most `limit` engine-accepted rows.
    pub fn new(limit: u64) -> Local {
        Local {
            limit,
            ..Local::default()
        }
    }

    /// Returns whether the store has reached its engine-accepted row limit.
    pub fn full(&self) -> bool {
        self.counts.taken >= self.limit
    }

    /// Returns cumulative storage counters for rows taken, re-proved, beaten, and refused.
    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// Returns all local rows valid at the node ending `lineage` in record order, paired with the
    /// validity of their nearest listed ancestor on `lineage`.
    pub fn usable(&self, lineage: &node::Lineage) -> Vec<(cut::LocalRef, validity::Validity)> {
        (0_u32..)
            .zip(&self.rows)
            .filter(|(_, row)| row.life() != Life::Refused)
            .filter_map(|(at, row)| {
                let (_, validity) = row.nearest(lineage)?;
                Some((cut::LocalRef::new(at), validity?))
            })
            .collect()
    }

    /// Returns the stored [`cut::Cut`] for `at`, or `None` if `at` is out of range.
    pub fn cut(&self, at: cut::LocalRef) -> Option<&cut::Cut> {
        self.rows.get(at.slot()).map(LocalRow::cut)
    }

    /// Returns the nodes where local row `at` was proved, in proof order.
    pub fn regions(&self, at: cut::LocalRef) -> Vec<node::NodeId> {
        self.rows
            .get(at.slot())
            .map(|row| row.regions().iter().map(|(node, _)| *node).collect())
            .unwrap_or_default()
    }

    /// Returns the total number of stored local rows (including refused records).
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Returns whether the store contains no records.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    // A row proved at the node `lineage` ends at, whose proof says it holds below that node.
    pub(crate) fn store(&mut self, cut: cut::Cut, lineage: &node::Lineage) -> Stored {
        let Some(node) = cut
            .proof()
            .validity()
            .and_then(|validity| match validity.region() {
                validity::Region::Below(node) => Some(node),
                validity::Region::Global => None,
            })
            .filter(|node| lineage.node() == Some(*node))
        else {
            return Stored::Elsewhere;
        };
        if self.full() {
            return Stored::Full;
        }
        let primitive = pool_row::Primitive::of(&cut);
        let key = pool::DirectionKey::of(&primitive);
        let standing = self.directions.get(&key).map_or(&[][..], Vec::as_slice);
        let mut same = None;
        for at in standing {
            let Some(held) = self.rows.get(at.slot()) else {
                continue;
            };
            if held.life() == Life::Refused {
                continue;
            }
            let usable = held.nearest(lineage).is_some();
            match (primitive.against(held.primitive()), usable) {
                (None, _) => return Stored::Overflow,
                (Some(Ordering::Equal | Ordering::Greater), true) => {
                    self.counts.beaten = self.counts.beaten.saturating_add(1);
                    return Stored::Beaten;
                }
                (Some(Ordering::Equal), false) if held.cut().terms() == cut.terms() => {
                    same = Some(*at);
                }
                (Some(_), _) => {}
            }
        }

        if let Some(at) = same
            && let Some(held) = self.rows.get_mut(at.slot())
        {
            held.proved(node, cut.proof().clone());
            self.counts.again = self.counts.again.saturating_add(1);
            return Stored::Again(at);
        }
        let at = cut::LocalRef::new(u32::try_from(self.rows.len()).unwrap_or(u32::MAX));
        self.rows.push(LocalRow::new(cut, node));
        self.directions.entry(key).or_default().push(at);
        Stored::New(at)
    }

    // The engine's answer for a row: taken, it counts towards the limit; refused, it is never
    // attached.
    pub(crate) fn settle(&mut self, at: cut::LocalRef, appended: lp::Appended) {
        let Some(row) = self.rows.get_mut(at.slot()) else {
            return;
        };
        match appended {
            lp::Appended::Applied(_) => {
                if row.life() == Life::Stored {
                    self.counts.taken = self.counts.taken.saturating_add(1);
                }
                row.turn(Life::InEngine);
            }
            lp::Appended::Refused => {
                self.counts.refused = self.counts.refused.saturating_add(1);
                row.turn(Life::Refused);
            }
        }
    }

    // A row the engine could never deactivate: never appended, so never attached.
    pub(crate) fn refuse(&mut self, at: cut::LocalRef) {
        if let Some(row) = self.rows.get_mut(at.slot()) {
            self.counts.refused = self.counts.refused.saturating_add(1);
            row.turn(Life::Refused);
        }
    }
}

/// Cumulative counters tracking outcomes in a [`Local`] store.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Rows accepted into the LP engine.
    pub taken: u64,
    /// Existing rows re-proved in another disjoint subtree.
    pub again: u64,
    /// Candidates rejected because an equally tight usable row already exists.
    pub beaten: u64,
    /// Rows refused by the engine or rejected as non-deactivatable.
    pub refused: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Life {
    Stored,
    InEngine,
    Refused,
}

#[derive(Clone, Debug)]
pub(crate) struct LocalRow {
    cut: cut::Cut,
    primitive: pool_row::Primitive,
    life: Life,
    regions: Vec<(node::NodeId, pool::Proof)>,
}

impl LocalRow {
    pub(crate) fn new(cut: cut::Cut, node: node::NodeId) -> LocalRow {
        let proof = cut.proof().clone();

        LocalRow {
            primitive: pool_row::Primitive::of(&cut),
            cut,
            life: Life::Stored,
            regions: vec![(node, proof)],
        }
    }

    pub(crate) fn cut(&self) -> &cut::Cut {
        &self.cut
    }

    pub(crate) fn primitive(&self) -> &pool_row::Primitive {
        &self.primitive
    }

    pub(crate) fn life(&self) -> Life {
        self.life
    }

    pub(crate) fn turn(&mut self, life: Life) {
        self.life = life;
    }

    pub(crate) fn regions(&self) -> &[(node::NodeId, pool::Proof)] {
        &self.regions
    }

    pub(crate) fn proved(&mut self, node: node::NodeId, proof: pool::Proof) {
        self.regions.push((node, proof));
    }

    pub(crate) fn nearest(
        &self,
        lineage: &node::Lineage,
    ) -> Option<(node::NodeId, Option<validity::Validity>)> {
        self.regions
            .iter()
            .filter_map(|(listed, proof)| Some((lineage.depth(*listed)?, *listed, proof)))
            .max_by_key(|(depth, _, _)| *depth)
            .map(|(_, listed, proof)| (listed, proof.validity()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stored {
    New(cut::LocalRef),
    Again(cut::LocalRef),
    Beaten,
    Full,
    Overflow,
    Elsewhere,
}

#[cfg(test)]
mod tests {
    use milp_simplex::row;

    use crate::cut;
    use crate::cut::{fixture, local, pool};
    use crate::lp::{self, column};
    use crate::model::column as core_column;
    use crate::model::level;
    use crate::space::{node, validity};
    use crate::testing::rng;

    fn columns() -> [column::Id; 2] {
        let mixed = fixture::Mixed::new(
            vec![(0, 3, core_column::Integrality::Integer); 2],
            vec![(vec![1, 1], row::Range::AtMost(4))],
        );
        let lp = mixed.lp();
        let mut ids = lp.formulation().map().columns().map(|(id, _)| id);

        [ids.next().unwrap(), ids.next().unwrap()]
    }

    fn id(sequence: u64) -> node::NodeId {
        node::NodeId::new(node::NodeId::epoch_of(level::Id::new(0), 0), sequence)
    }

    // The row a node round proves at `node`: its proof holds below that node alone.
    fn cut(
        [first, second]: [column::Id; 2],
        (x, y): (i64, i64),
        upper: i64,
        node: u64,
    ) -> cut::Cut {
        cut::Cut::new(
            vec![(first, x), (second, y)],
            upper,
            cut::Family::Knapsack,
            pool::Proof::Legacy {
                boxes: validity::Validity::below(id(node)),
            },
        )
    }

    // The engine's answer for a row it took, read from a row a node LP takes.
    fn applied() -> lp::Appended {
        let mixed = fixture::Mixed::new(
            vec![(0, 3, core_column::Integrality::Integer); 2],
            vec![(vec![1, 1], row::Range::AtMost(4))],
        );
        let mut lp = mixed.lp();
        let every = lp.formulation().problem().validity();
        let [first, _] = columns();

        lp.append(&[(first, 1)], 1, every, None).unwrap()
    }

    // A random tree of `count` nodes, each one's parent created before it, as its lineages.
    fn tree(draw: &mut rng::Rng, count: u64) -> Vec<node::Lineage> {
        let mut lineages: Vec<node::Lineage> = vec![node::Lineage::root(id(0))];
        for node in 1..count {
            let parent = draw.range(0, node - 1) as usize;
            let lineage = lineages.get(parent).unwrap().child(id(node));
            lineages.push(lineage);
        }

        lineages
    }

    // What the store must hold, read the slow way: each record's terms, side and the nodes it was
    // proved at; usable at a node when a listed node is on its lineage, under the deepest one.
    #[derive(Default)]
    struct Model {
        records: Vec<((i64, i64), i64, Vec<u64>, bool)>,
    }

    impl Model {
        fn usable(&self, lineage: &node::Lineage) -> Vec<(cut::LocalRef, validity::Validity)> {
            self.records
                .iter()
                .enumerate()
                .filter(|(_, (_, _, _, refused))| !refused)
                .filter_map(|(at, (_, _, regions, _))| {
                    let nearest = regions
                        .iter()
                        .filter_map(|node| Some((lineage.depth(id(*node))?, *node)))
                        .max()?;
                    Some((
                        cut::LocalRef::new(at as u32),
                        validity::Validity::below(id(nearest.1)),
                    ))
                })
                .collect()
        }

        // A primitive direction is its own key here, so a side compares directly.
        fn store(
            &mut self,
            direction: (i64, i64),
            upper: i64,
            node: u64,
            lineage: &node::Lineage,
        ) -> local::Stored {
            let usable = self.usable(lineage);
            let beaten = self
                .records
                .iter()
                .enumerate()
                .any(|(at, (held, side, _, _))| {
                    *held == direction
                        && *side <= upper
                        && usable.iter().any(|(listed, _)| listed.slot() == at)
                });
            if beaten {
                return local::Stored::Beaten;
            }
            if let Some(at) = self.records.iter().position(|(held, side, _, refused)| {
                *held == direction && *side == upper && !refused
            }) {
                self.records.get_mut(at).unwrap().2.push(node);
                return local::Stored::Again(cut::LocalRef::new(at as u32));
            }
            self.records.push((direction, upper, vec![node], false));
            local::Stored::New(cut::LocalRef::new(self.records.len() as u32 - 1))
        }
    }

    // Over random trees and rows proved at random nodes, the store keeps one record per row with a
    // region per node it was proved at off every listed node's subtree, turns a row away only where a
    // row of its direction as tight is usable, keeps a tighter one beside it rather than replace it,
    // and at every node finds usable exactly the rows with a listed node on the node's lineage, each
    // holding below the nearest.
    #[test]
    fn region_lists_are_usable_exactly_below_a_listed_node() {
        let columns = columns();
        let directions = [(1, 1), (1, 2), (2, 1)];
        let (mut again, mut beaten, mut split) = (0, 0, 0);

        for seed in 0..64 {
            let mut draw = rng::Rng::new(seed, 11);
            let count = 2 + draw.range(0, 30);
            let lineages = tree(&mut draw, count);
            let mut store = local::Local::new(u64::MAX);
            let mut model = Model::default();
            for _ in 0..draw.range(1, 40) {
                let node = draw.range(0, lineages.len() as u64 - 1);
                let lineage = lineages.get(node as usize).unwrap();
                let direction = *directions.get(draw.range(0, 2) as usize).unwrap();
                let upper = draw.range(1, 3) as i64;
                let looser = model.usable(lineage).iter().any(|(at, _)| {
                    let (held, side, _, _) = model.records.get(at.slot()).unwrap();
                    *held == direction && *side > upper
                });

                let expected = model.store(direction, upper, node, lineage);
                let stored = store.store(cut(columns, direction, upper, node), lineage);
                assert_eq!(stored, expected, "seed {seed}");
                match stored {
                    local::Stored::New(at) | local::Stored::Again(at) => {
                        // A row the engine refuses is never usable again, nor kept for a region.
                        match draw.range(0, 9) == 0 {
                            true => {
                                store.settle(at, lp::Appended::Refused);
                                model.records.get_mut(at.slot()).unwrap().3 = true;
                            }
                            false => store.settle(at, applied()),
                        }
                    }
                    _ => {}
                }
                again += u64::from(matches!(stored, local::Stored::Again(_)));
                beaten += u64::from(stored == local::Stored::Beaten);
                split += u64::from(looser && matches!(stored, local::Stored::New(_)));
                for (at, (_, _, regions, _)) in model.records.iter().enumerate() {
                    let listed: Vec<node::NodeId> = regions.iter().map(|node| id(*node)).collect();
                    assert_eq!(store.regions(cut::LocalRef::new(at as u32)), listed);
                }
                for lineage in &lineages {
                    assert_eq!(store.usable(lineage), model.usable(lineage), "seed {seed}");
                }
            }
        }

        assert!(
            again > 0 && beaten > 0 && split > 0,
            "{again} {beaten} {split}"
        );
    }

    // A store at its limit takes no more rows, and a row whose proof does not hold below the node it
    // is stored at is refused.
    #[test]
    fn a_full_store_and_a_misplaced_row_take_nothing() {
        let columns = columns();
        let lineage = node::Lineage::root(id(0)).child(id(1));
        let mut store = local::Local::new(1);

        let first = store.store(cut(columns, (1, 1), 2, 1), &lineage);
        let local::Stored::New(at) = first else {
            panic!("{first:?}");
        };
        assert_eq!(
            store.store(cut(columns, (1, 2), 2, 0), &lineage),
            local::Stored::Elsewhere
        );
        store.settle(at, applied());
        assert!(store.full());
        assert_eq!(
            store.store(cut(columns, (1, 2), 2, 1), &lineage),
            local::Stored::Full
        );
        assert_eq!(
            store.counts(),
            local::Counts {
                taken: 1,
                again: 0,
                beaten: 0,
                refused: 0,
            }
        );
    }
}
