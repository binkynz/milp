//! Node-level cutting-plane loops (`NodeRound`) and local-row synchronization (`NodeBatch`).

use milp_simplex::bound;

use crate::cut::gomory::settings as gomory_settings;
use crate::cut::round::batch;
use crate::cut::settings::{node, purge};
use crate::cut::{context, local, pool, round, separation};
use crate::lp::{self, chunk, objective, pivots, vertex};
use crate::space::{node as space_node, shared, validity};
use crate::{cut, invariant};

/// Inputs required to open a [`NodeRound`] at a tree node's LP optimum.
pub struct Start<'a> {
    /// Active node LP positioned at the target branch-and-bound node.
    pub lp: &'a lp::NodeLp,
    /// Root-prepared separators and level-entry boxes.
    pub separators: &'a separation::Separators,
    /// Additional validity scope (such as a level cutoff) joined with the node's subtree region.
    pub scoped: validity::Validity,
    /// Primal LP optimum at the node.
    pub point: vertex::Vertex,
    /// Safe dual bound at the node's LP optimum.
    pub bound: bound::Safe,
    /// Maximum pivots allowed per re-solve inside the node cut loop.
    pub cap: pivots::Pivots,
    /// Node-level cut separation settings.
    pub settings: node::Node,
    /// Depth of the current node in the branch-and-bound tree.
    pub depth: u32,
}

/// Borrowed state required for one action of [`NodeRound::advance`].
pub struct Step<'a, S> {
    /// Active node LP engine and formulation.
    pub lp: &'a mut lp::NodeLp,
    /// Shared cross-level cut pool.
    pub pool: &'a mut pool::CutPool,
    /// Level-scoped store holding subtree-valid node cuts.
    pub local: &'a mut local::Local,
    /// Active level objective.
    pub objective: &'a objective::Objective,
    /// Adaptive simplex chunk sizer.
    pub chunk: &'a mut chunk::Chunk,
    /// Shared search state and work/event recorders.
    pub shared: &'a mut S,
    /// Immutable cut-loop configuration.
    pub context: context::Context,
}

/// Cutting-plane loop executed at a branch-and-bound node over narrowed node boxes.
///
/// Cuts derived over the node's boxes hold only below that node and enter the level's
/// [`local::Local`] store; global Gomory cuts (when configured) enter the shared [`pool::CutPool`].
#[derive(Debug)]
pub struct NodeRound {
    round: round::Round,
    scans: node::Scan,
}

impl NodeRound {
    /// Opens a node cut loop from `start`.
    ///
    /// Returns `None` at a level's root or if the node's boxes and `start.scoped` have no common
    /// validity region.
    pub fn new(start: Start<'_>) -> Option<NodeRound> {
        let node = start.lp.lineage().node()?;
        let scoped = validity::Validity::below(node).join(start.scoped)?;
        let boxes = start.separators.boxes().at(start.lp, scoped)?;
        let tableau = match start.settings.gomory {
            node::Gomory::Global => Some(start.separators.boxes().clone()),
            node::Gomory::Off | node::Gomory::Local => None,
        };

        Some(NodeRound {
            round: round::Round::at_node(
                start.lp,
                (boxes, tableau),
                start.point,
                start.bound,
                start.cap,
                start.separators.separation().clone(),
                start.settings.stall_rounds,
            ),
            scans: match start.settings.scans(start.depth) {
                true => node::Scan::On,
                false => node::Scan::Off,
            },
        })
    }

    /// Executes one deterministic action of the node cut loop and returns progress and work spent.
    ///
    /// Fails with [`invariant::Error`] if an engine append, deactivation, or validity invariant
    /// is violated.
    pub fn advance<S: shared::Shared>(
        &mut self,
        step: Step<'_, S>,
    ) -> Result<(round::Advanced, round::Taken), invariant::Error> {
        let mut settings = step.context.settings();
        if self.scans == node::Scan::On {
            settings.purge.reoffer = purge::Reoffer::On;
        }
        let families = match settings.node.gomory {
            node::Gomory::Off => step.context.families().without(cut::Family::Gomory),
            node::Gomory::Global | node::Gomory::Local => step.context.families(),
        };
        let tableau = match settings.node.aside {
            node::Aside::Root => step.context.gomory(),
            node::Aside::Charged => gomory_settings::Settings {
                aside: gomory_settings::Aside::Charged,
                ..step.context.gomory()
            },
        };
        let context = context::Context::new(
            families,
            tableau,
            settings,
            step.context.weights(),
            step.context.grain(),
            step.context.net(),
        );

        self.round.step(round::Step {
            lp: step.lp,
            pool: step.pool,
            local: Some(step.local),
            objective: step.objective,
            chunk: step.chunk,
            shared: step.shared,
            context,
        })
    }

    /// Returns the narrowed node boxes read by this loop.
    pub fn boxes(&self) -> &crate::lp::boxes::Boxes {
        self.round.boxes()
    }

    /// Drains the deferred pool purge list held at loop completion for the next node batch.
    pub fn take_held(&mut self) -> Vec<cut::PoolRef> {
        self.round.take_held()
    }
}

/// Synchronizes local cut attachment and deferred pool deactivations when entering a search node.
///
/// Detaches local cuts no longer valid at the node, reactivates or appends local cuts valid at the
/// node with updated validity scopes, and applies held pool purges. An empty batch makes no engine
/// calls.
pub struct NodeBatch<'a> {
    lp: &'a mut lp::NodeLp,
    pool: &'a mut pool::CutPool,
    local: &'a mut local::Local,
}

impl<'a> NodeBatch<'a> {
    /// Creates a node batch over `lp`, the shared `pool`, and the level's `local` store.
    pub fn new(
        lp: &'a mut lp::NodeLp,
        pool: &'a mut pool::CutPool,
        local: &'a mut local::Local,
    ) -> NodeBatch<'a> {
        NodeBatch { lp, pool, local }
    }

    /// Moves the node LP to `lineage`, reconciles local rows, and applies `held` pool purges.
    ///
    /// Fails with [`invariant::Error`] if the engine refuses to detach an invalid row or if a
    /// stored local row cannot be resolved.
    pub fn run(
        self,
        lineage: space_node::Lineage,
        held: &[cut::PoolRef],
        purge: purge::Purge,
    ) -> Result<Applied, invariant::Error> {
        let at = || invariant::Error::new(&"cut::node_batch");
        let usable = self.local.usable(&lineage);
        self.lp.at(lineage);
        let attached: Vec<cut::LocalRef> = self
            .lp
            .records()
            .filter_map(|(record, _)| record.local())
            .filter(|record| !self.lp.is_deactivated(cut::RowRef::Local(*record)))
            .collect();
        let leaving: Vec<cut::RowRef> = attached
            .iter()
            .filter(|record| {
                usable
                    .binary_search_by_key(*record, |(listed, _)| *listed)
                    .is_err()
            })
            .map(|record| cut::RowRef::Local(*record))
            .collect();
        let (back, missing): (Vec<_>, Vec<_>) = usable
            .iter()
            .filter(|(record, _)| attached.binary_search(record).is_err())
            .map(|(record, _)| cut::RowRef::Local(*record))
            .partition(|record| self.lp.row(*record).is_some());

        self.lp.deactivate(&leaving)?;
        self.lp.reactivate(&back)?;
        for record in &missing {
            let row = record.local().ok_or_else(at)?;
            let (_, validity) = usable
                .iter()
                .find(|(listed, _)| *listed == row)
                .ok_or_else(at)?;
            let cut = self.local.cut(row).ok_or_else(at)?;
            let answer = self
                .lp
                .append(cut.terms(), cut.upper(), *validity, Some(*record))?;
            if answer == lp::Appended::Refused {
                self.local.refuse(row);
            }
        }
        for (record, validity) in &usable {
            let record = cut::RowRef::Local(*record);
            if self
                .lp
                .scope(record)
                .is_some_and(|scope| scope != *validity)
            {
                self.lp.rescope(record, *validity);
            }
        }
        batch::Batch::new(self.lp, self.pool, None).deactivate(held, purge)?;

        Ok(Applied {
            detached: leaving.len(),
            attached: back.len().saturating_add(missing.len()),
        })
    }
}

/// Counts of local rows detached from and attached to the node LP by [`NodeBatch::run`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Applied {
    /// Number of local rows deactivated because the search left their valid subtree.
    pub detached: usize,
    /// Number of local rows reactivated or freshly appended for the current node.
    pub attached: usize,
}

#[cfg(test)]
mod tests {
    use milp_simplex::{exact, outcome, row, solve};

    use crate::cut;
    use crate::cut::settings::purge;
    use crate::cut::{fixture, local, node, pool};
    use crate::lp;
    use crate::lp::row as lp_row;
    use crate::model::{column, level};
    use crate::space::{node as space_node, validity};
    use crate::testing::rng;

    fn id(sequence: u64) -> space_node::NodeId {
        space_node::NodeId::new(space_node::NodeId::epoch_of(level::Id::new(0), 0), sequence)
    }

    // The LP solved to its optimum, its exact bound; none when it has no point.
    fn bound(lp: &mut lp::NodeLp) -> Option<exact::Value> {
        match lp
            .engine_mut()
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(100_000),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            })
            .unwrap()
        {
            outcome::Outcome::Optimal(view) => Some(view.safe().unwrap().unwrap().value()),
            outcome::Outcome::Infeasible(_) => None,
            other => panic!("not solved: {other:?}"),
        }
    }

    // A random covering program over continuous columns with a positive objective, so every LP over
    // it and any rows added is bounded.
    fn program(draw: &mut rng::Rng) -> fixture::Mixed {
        let count = draw.range(3, 5) as usize;
        let columns = (0..count)
            .map(|_| (0, draw.range(1, 9) as i64, column::Integrality::Continuous))
            .collect();
        let rows = (0..draw.range(1, 3))
            .map(|_| {
                let terms: Vec<i64> = (0..count).map(|_| draw.range(0, 3) as i64).collect();
                (terms, row::Range::AtLeast(draw.range(0, 4) as i64))
            })
            .collect();
        let costs = (0..count).map(|_| draw.range(1, 5) as i64).collect();

        fixture::Mixed::costed(columns, rows, costs)
    }

    // Random dives over a random tree, attaching and detaching local rows at each node reached and
    // proving new ones there now and then: at every node the LP reaches the exact bound of a fresh LP
    // built from the problem's rows and the local rows usable there, on its grid, holds exactly those cut rows in
    // scope, and joins its rows' validities to the deepest region among them.
    #[test]
    fn a_node_batch_leaves_the_lp_of_the_rows_usable_there() {
        let (mut checked, mut detached) = (0, 0);
        for seed in 0..60 {
            let mut draw = rng::Rng::new(seed, 23);
            let mixed = program(&mut draw);
            let mut lp = mixed.lp();
            let mut pool = pool::CutPool::new();
            let mut store = local::Local::new(u64::MAX);
            let mut lineages = vec![space_node::Lineage::root(id(0))];
            for n in 1..draw.range(2, 25) {
                let parent = draw.range(0, n - 1) as usize;
                lineages.push(lineages.get(parent).unwrap().child(id(n)));
            }
            let columns: Vec<_> = lp.formulation().map().columns().map(|(at, _)| at).collect();

            for _ in 0..40 {
                let n = draw.range(0, lineages.len() as u64 - 1);
                let lineage = lineages.get(n as usize).unwrap().clone();
                let applied = node::NodeBatch::new(&mut lp, &mut pool, &mut store)
                    .run(lineage.clone(), &[], purge::Purge::default())
                    .unwrap();
                detached += applied.detached;
                if draw.range(0, 2) == 0 {
                    let terms: Vec<_> = columns
                        .iter()
                        .map(|at| (*at, -(draw.range(0, 2) as i64)))
                        .filter(|(_, value)| *value != 0)
                        .collect();
                    if !terms.is_empty() {
                        let upper = -(draw.range(0, 6) as i64);
                        let proved = cut::Cut::new(
                            terms,
                            upper,
                            cut::Family::Mir,
                            pool::Proof::Legacy {
                                boxes: validity::Validity::below(id(n)),
                            },
                        );
                        if let local::Stored::New(_) | local::Stored::Again(_) =
                            store.store(proved, &lineage)
                        {
                            node::NodeBatch::new(&mut lp, &mut pool, &mut store)
                                .run(lineage.clone(), &[], purge::Purge::default())
                                .unwrap();
                        }
                    }
                }

                let usable = store.usable(&lineage);
                let mut fresh = mixed.lp();
                let every = fresh.formulation().problem().validity();
                for (at, _) in &usable {
                    let cut = store.cut(*at).unwrap().clone();
                    let _ = fresh.append(cut.terms(), cut.upper(), every, None).unwrap();
                }
                let level = level::Id::new(0);
                let scoped: Vec<cut::RowRef> = lp
                    .records()
                    .filter(|(at, _)| !lp.is_deactivated(*at))
                    .map(|(at, _)| at)
                    .collect();
                let listed: Vec<cut::RowRef> = usable
                    .iter()
                    .map(|(at, _)| cut::RowRef::Local(*at))
                    .collect();
                assert_eq!(scoped, listed, "seed {seed}");
                assert_eq!(
                    lp.formulation()
                        .active(level)
                        .filter(|row| row.origin() == lp_row::Origin::Cut)
                        .count(),
                    usable.len(),
                    "seed {seed}"
                );
                let joined = validity::Validity::joined_along(
                    every,
                    usable.iter().map(|(_, validity)| *validity),
                    &lineage,
                );
                assert_eq!(lp.validity(), joined, "seed {seed}");
                // Both bounds are safe, each from its own multipliers: equal on the objective's grid
                // and within the engine's tolerance.
                let (ours, theirs) = (bound(&mut lp), bound(&mut fresh));
                assert_eq!(
                    ours.map(|value| value.ceil_scaled(0)),
                    theirs.map(|value| value.ceil_scaled(0)),
                    "seed {seed}"
                );
                if let (Some(ours), Some(theirs)) = (ours, theirs) {
                    assert!(
                        (ours.approximate() - theirs.approximate()).abs() < 1e-6,
                        "seed {seed}"
                    );
                }
                checked += 1;
            }
        }

        assert!(checked > 2_000 && detached > 100, "{checked} {detached}");
    }
}
