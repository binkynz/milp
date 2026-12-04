//! Open branch-and-bound node records and per-node lifecycle state.

pub mod path;

use std::sync::Arc;

use milp_core::lp::{change, column, trail};
use milp_core::space::node;
use milp_simplex::basis;

use crate::branch;

/// An open subproblem in a level's branch-and-bound tree.
///
/// Stores the node's decision path and proven lower bound, shared warm-start basis state,
/// lineage and creation identity, and single-retry / single-cut-loop progress flags.
#[derive(Clone, Debug)]
pub struct Node {
    identity: NodeIdentity,
    bounds: NodeBounds,
    warmth: NodeWarmth,
    progress: NodeProgress,
}

impl Node {
    /// Creates the level root node with initial lower `bound` in the tree of `epoch`.
    pub fn root(bound: bound::Bound, epoch: u32) -> Node {
        Node {
            identity: NodeIdentity {
                sequence: 0,
                depth: 0,
                place: Place::Root,
                lineage: node::Lineage::root(node::NodeId::new(epoch, 0)),
                origin: None,
            },
            bounds: NodeBounds {
                path: path::Path::default(),
                own: 0,
                bound,
            },
            warmth: NodeWarmth {
                warm: warm::Held::Root,
                rebases: 0,
            },
            progress: NodeProgress {
                attempt: Attempt::First,
                looped: Looped::No,
            },
        }
    }

    /// Creates a child node extending `self` with branching `change`, shared `warm` start and
    /// forked `lineage`, inherited/probed `bound`, creation `sequence`, and pseudocost `origin`.
    pub fn child(
        &self,
        change: change::Change,
        warm: &warm::Warm,
        fork: &node::Lineage,
        bound: bound::Bound,
        sequence: u64,
        origin: Option<Origin>,
    ) -> Node {
        let depth = self.identity.depth.saturating_add(1);

        Node {
            identity: NodeIdentity {
                sequence,
                depth,
                place: Place::Child,
                lineage: node::Lineage::below(
                    fork,
                    node::NodeId::new(self.id().map_or(0, |id| id.epoch()), sequence),
                ),
                origin,
            },
            bounds: NodeBounds {
                path: self.bounds.path.branched(change),
                own: 1,
                bound: self.bounds.bound.max(bound),
            },
            warmth: NodeWarmth {
                warm: warm::Held::Kept(warm.clone()),
                rebases: 0,
            },
            progress: NodeProgress {
                attempt: Attempt::First,
                looped: Looped::No,
            },
        }
    }

    /// Returns this node narrowed by `changes` attributed to `reason` at the current depth.
    pub fn narrowed(self, changes: &[change::Change], reason: trail::Reason) -> Node {
        Node {
            bounds: NodeBounds {
                path: self.bounds.path.narrowed(changes, reason),
                own: self.bounds.own + changes.len(),
                ..self.bounds
            },
            ..self
        }
    }

    /// Returns this node with its proven lower bound raised to at least `bound`.
    pub fn raised(self, bound: bound::Bound) -> Node {
        Node {
            bounds: NodeBounds {
                bound: self.bounds.bound.max(bound),
                ..self.bounds
            },
            ..self
        }
    }

    /// Replaces the node's warm start with a fresh optimal `basis` snapshot taken at this node.
    pub fn rebased(self, basis: Arc<basis::Snapshot>) -> Node {
        let rebases = self.warmth.rebases.saturating_add(1);

        Node {
            warmth: NodeWarmth {
                warm: warm::Held::Kept(warm::Warm::new(
                    basis,
                    warm::Id::new(self.identity.sequence, rebases),
                )),
                rebases,
            },
            ..self
        }
    }

    /// Identifier assigned to a basis snapshot created at this node's current rebase count.
    pub fn made(&self) -> warm::Id {
        warm::Id::new(self.identity.sequence, self.warmth.rebases)
    }

    /// Marks this node's single per-node cut loop as completed.
    pub fn looped(self) -> Node {
        Node {
            progress: NodeProgress {
                looped: Looped::Yes,
                ..self.progress
            },
            ..self
        }
    }

    /// Marks this node for its one allowed retry solve with a possibly stronger `bound`.
    pub fn retried(self, bound: bound::Bound) -> Node {
        Node {
            bounds: NodeBounds {
                bound: self.bounds.bound.max(bound),
                ..self.bounds
            },
            progress: NodeProgress {
                attempt: Attempt::Retry,
                ..self.progress
            },
            ..self
        }
    }

    /// Decision path from the level root to this node.
    pub fn path(&self) -> &path::Path {
        &self.bounds.path
    }

    /// Suffix of path decisions not already present in the parent node's LP state.
    pub fn own(&self) -> path::Decisions<'_> {
        self.bounds.path.last(self.bounds.own)
    }

    /// Basis snapshot to load when jumping to this node, or `None` for the root or a shed record.
    pub fn basis(&self) -> Option<&Arc<basis::Snapshot>> {
        self.warm().map(warm::Warm::basis)
    }

    /// Shared warm-start record held by this node, if retained.
    pub fn warm(&self) -> Option<&warm::Warm> {
        match &self.warmth.warm {
            warm::Held::Kept(warm) => Some(warm),
            warm::Held::Root | warm::Held::Shed => None,
        }
    }

    /// Returns `true` for every non-root node (whether its basis snapshot is kept or shed).
    pub fn warmed(&self) -> bool {
        !matches!(self.warmth.warm, warm::Held::Root)
    }

    /// Drops any retained warm-start snapshot while preserving non-root status.
    pub fn shed(self) -> Node {
        match self.warmth.warm {
            warm::Held::Kept(_) => Node {
                warmth: NodeWarmth {
                    warm: warm::Held::Shed,
                    ..self.warmth
                },
                ..self
            },
            warm::Held::Root | warm::Held::Shed => self,
        }
    }

    /// Proven lower bound carried by this node.
    pub fn bound(&self) -> bound::Bound {
        self.bounds.bound
    }

    /// Creation sequence number within this level's tree.
    pub fn sequence(&self) -> u64 {
        self.identity.sequence
    }

    /// Canonical `(bound, sequence)` key used to identify and order this node.
    pub fn key(&self) -> (bound::Bound, u64) {
        (self.bounds.bound, self.identity.sequence)
    }

    /// Whether this node has already executed its per-node cut loop.
    pub fn has_looped(&self) -> Looped {
        self.progress.looped
    }

    /// Whether this node is on its first LP solve or its one permitted retry.
    pub fn attempt(&self) -> Attempt {
        self.progress.attempt
    }

    /// Parent branching origin recorded for pseudocost updates, if any.
    pub fn origin(&self) -> Option<Origin> {
        self.identity.origin
    }

    /// Whether this node is the level root or a branched child.
    pub fn place(&self) -> Place {
        self.identity.place
    }

    /// Branching depth below the level root.
    pub fn depth(&self) -> u32 {
        self.identity.depth
    }

    /// Unique node identifier in the solve, combining tree epoch and creation sequence.
    pub fn id(&self) -> Option<node::NodeId> {
        self.identity.lineage.node()
    }

    /// Ancestor lineage from the tree root through this node.
    pub fn lineage(&self) -> &node::Lineage {
        &self.identity.lineage
    }
}

/// Whether a node is on its initial LP solve or its single permitted pivot-doubled retry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Attempt {
    /// Initial LP solve at the standard pivot cap.
    First,
    /// Single retry at double the pivot cap after an unfinished first attempt.
    Retry,
}

/// Whether a node's per-node cutting-plane loop has already run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Looped {
    /// Cut loop has not run on this node yet.
    No,
    /// Cut loop already ran; subsequent retries will not run another loop.
    Yes,
}

/// Parent branching metadata used to teach pseudocosts once a child's LP reaches an optimum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Origin {
    column: column::Id,
    direction: branch::Direction,
    distance: f64,
    objective: f64,
}

impl Origin {
    /// Records the branched `column`, `direction`, fractional `distance`, and parent LP
    /// `objective`.
    pub fn new(
        column: column::Id,
        direction: branch::Direction,
        distance: f64,
        objective: f64,
    ) -> Origin {
        Origin {
            column,
            direction,
            distance,
            objective,
        }
    }

    /// Node LP column that was branched to create this child.
    pub fn column(&self) -> column::Id {
        self.column
    }

    /// Direction (`Down` or `Up`) taken by this child.
    pub fn direction(&self) -> branch::Direction {
        self.direction
    }

    /// Fractional distance from the parent LP value to the child's enforced bound.
    pub fn distance(&self) -> f64 {
        self.distance
    }

    /// Parent LP optimal objective in engine units.
    pub fn objective(&self) -> f64 {
        self.objective
    }
}

/// Position of a node in its level tree, distinguishing level-wide root scope from subtree scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Place {
    /// Level root node whose reduced-cost fixings hold for the entire level.
    Root,
    /// Descendant node created by branching whose fixings hold only in its subtree.
    Child,
}

#[derive(Clone, Debug)]
struct NodeIdentity {
    sequence: u64,
    depth: u32,
    place: Place,
    lineage: node::Lineage,
    origin: Option<Origin>,
}

#[derive(Clone, Debug)]
struct NodeBounds {
    path: path::Path,
    own: usize,
    bound: bound::Bound,
}

#[derive(Clone, Debug)]
struct NodeWarmth {
    warm: warm::Held,
    rebases: u32,
}

#[derive(Clone, Copy, Debug)]
struct NodeProgress {
    attempt: Attempt,
    looped: Looped,
}

pub mod bound {
    //! Exact node lower bounds for best-bound ordering and pruning.

    use milp_core::model::value;

    /// A node's proven lower bound on the active level's minimized objective.
    ///
    /// [`Bound::Unknown`] sorts before every [`Bound::At`] value so best-bound search prioritizes
    /// unbounded nodes and keeps the level's proven bound unknown while any unbounded node stays open.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Bound {
        /// No valid lower bound has been proved for this node yet.
        Unknown,
        /// Exact proven lower bound (integral on grid levels, exact rational otherwise).
        At(value::Value),
    }

    impl Bound {
        /// Wraps an optional proven value into a [`Bound`].
        pub fn of(value: Option<value::Value>) -> Bound {
            value.map_or(Bound::Unknown, Bound::At)
        }

        /// Returns the proven value, or `None` when the bound is [`Bound::Unknown`].
        pub fn known(self) -> Option<value::Value> {
            match self {
                Bound::Unknown => None,
                Bound::At(value) => Some(value),
            }
        }
    }
}

pub(crate) mod footprint {
    //! Declared deterministic byte footprints for tree records and warm starts.

    use milp_core::control::memory;
    use milp_simplex::basis;

    use crate::node;

    /// Declared byte sizes charged by the tree memory account.
    ///
    /// Sizes are declared constants rather than `size_of` queries so memory accounting and soft/hard
    /// tree-memory thresholds stay strictly deterministic across architectures and toolchains.
    pub struct Footprint;

    impl Footprint {
        /// Fixed byte charge for a node record together with its queue key.
        pub const HEADER: u64 = 176;
        /// Byte charge for a narrow (binary 0/1 branching) path entry.
        pub const NARROW: u64 = 4;
        /// Byte charge for a wide (general bound or narrowing) path entry.
        pub const WIDE: u64 = 24;
        /// Byte charge for one ancestor link in a node's lineage.
        pub const LINK: u64 = 16;
        /// Byte charge for one stuck node bound retained after abandonment.
        pub const STUCK: u64 = 32;
        /// Byte charge for one dual steepest-edge weight stored in a warm start.
        pub const WEIGHT: u64 = 8;
        const STATUSES_PER_BYTE: u64 = 4;

        /// Breakdown of `node`'s owned bytes by component.
        pub fn parts(node: &node::Node) -> memory::Shape {
            let (narrow, wide) = node.path().widths();
            let (narrow, wide) = (Footprint::count(narrow), Footprint::count(wide));
            let shared: usize = node.lineage().shared().map(|(_, length)| length).sum();
            let links = Footprint::count(node.lineage().len().saturating_sub(shared));

            memory::Shape {
                records: 1,
                header: Footprint::HEADER,
                narrow: Footprint::NARROW.saturating_mul(narrow),
                wide: Footprint::WIDE.saturating_mul(wide),
                links: Footprint::LINK.saturating_mul(links),
                narrow_entries: narrow,
                wide_entries: wide,
                depth: u64::from(node.depth()),
                ..memory::Shape::default()
            }
        }

        /// Declared `(statuses_bytes, weights_bytes)` footprint of a basis snapshot from its stored
        /// dimensions.
        pub fn warm(basis: &basis::Snapshot) -> (u64, u64) {
            let (statuses, weights) = basis.footprint();

            (
                u64::from(statuses).div_ceil(Footprint::STATUSES_PER_BYTE),
                Footprint::WEIGHT.saturating_mul(u64::from(weights)),
            )
        }

        fn count(count: usize) -> u64 {
            u64::try_from(count).unwrap_or(u64::MAX)
        }
    }
}

pub(crate) mod fork {
    //! Branching fork records that materialize up and down child nodes.

    use std::sync::Arc;

    use milp_core::lp::{change, vertex};
    use milp_simplex::{basis, bound as engine_bound};

    use crate::branch;
    use crate::node::{self, bound, warm};
    use crate::tree::settle;

    /// A branching decision at a settled node, holding the parent node, chosen candidate, shared
    /// warm-start basis, and child metadata.
    #[derive(Clone, Debug)]
    pub struct Fork {
        node: node::Node,
        candidate: branch::Candidate,
        warm: warm::Warm,
        down: Child,
        up: Child,
    }

    impl Fork {
        /// Constructs a fork splitting `node` on `candidate` with shared parent `basis` and child
        /// bounds/origins `down` and `up`.
        pub fn new(
            node: node::Node,
            candidate: branch::Candidate,
            basis: Arc<basis::Snapshot>,
            down: Child,
            up: Child,
        ) -> Fork {
            let warm = warm::Warm::new(basis, node.made());

            Fork {
                node,
                candidate,
                warm,
                down,
                up,
            }
        }

        /// Builds a fork from a settled `optimum`, computing each child's pseudocost origin from
        /// `optimum`'s vertex and objective alongside probed bounds `down` and `up`.
        pub fn split(
            node: node::Node,
            candidate: branch::Candidate,
            optimum: &settle::Optimum,
            down: bound::Bound,
            up: bound::Bound,
        ) -> Fork {
            let child = |direction, bound| {
                let distance = candidate.distance(optimum.vertex(), direction);
                let origin = (distance > vertex::Vertex::INTEGRALITY).then(|| {
                    node::Origin::new(candidate.column(), direction, distance, optimum.objective())
                });
                Child::new(bound, origin)
            };

            Fork::new(
                node,
                candidate,
                optimum.basis().clone(),
                child(branch::Direction::Down, down),
                child(branch::Direction::Up, up),
            )
        }

        /// Materializes `[up, down]` child nodes numbered `sequence` and `sequence + 1`.
        ///
        /// Up is numbered first so equal-bound ties visit the raised child before the lowered child.
        pub fn children(&self, sequence: u64) -> [node::Node; 2] {
            let column = self.candidate.column();
            let below = self.candidate.below();
            let up = change::Change::new(column, engine_bound::Side::Lower, below + 1);
            let down = change::Change::new(column, engine_bound::Side::Upper, below);
            let ancestors = self.node.lineage().fork();

            [
                self.node.child(
                    up,
                    &self.warm,
                    &ancestors,
                    self.up.bound(),
                    sequence,
                    self.up.origin(),
                ),
                self.node.child(
                    down,
                    &self.warm,
                    &ancestors,
                    self.down.bound(),
                    sequence + 1,
                    self.down.origin(),
                ),
            ]
        }
    }

    /// Information known about one child of a [`Fork`] before solving it.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Child {
        bound: bound::Bound,
        origin: Option<node::Origin>,
    }

    impl Child {
        /// Creates child metadata from a probed `bound` and optional pseudocost `origin`.
        pub fn new(bound: bound::Bound, origin: Option<node::Origin>) -> Child {
            Child { bound, origin }
        }

        /// Bound proved for this child during strong-branch probing (or [`bound::Bound::Unknown`]).
        pub fn bound(&self) -> bound::Bound {
            self.bound
        }

        /// Branching origin used to update pseudocosts when this child's LP settles.
        pub fn origin(&self) -> Option<node::Origin> {
            self.origin
        }
    }
}

pub mod pending {
    //! Deferred root-LP chunk bound status.

    /// Whether a level's root LP holds an unproved exact bound from its last unfinished chunk.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Pending {
        /// No deferred chunk bound awaits proving.
        No,
        /// The last unfinished root chunk deferred proving its exact bound until requested.
        Chunk,
    }
}

pub(crate) mod queue {
    //! Best-bound node selection, turned depth-first under memory pressure.
    //!
    //! # References
    //!
    //! - A. H. Land, A. G. Doig (1960). An automatic method of solving discrete programming problems. Econometrica 28(3):497-520.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use std::cmp::Reverse;
    use std::collections::{BTreeMap, BTreeSet};

    use crate::node::{self, bound};

    // Open nodes in the selection order, so the next node is always the same one: by bound, then
    // creation order, or newest first once the tree turned depth-first. The least bound never reads
    // the selection order: in best-bound order it is the first key, and in any other the queue keeps
    // a bound index beside it. The steps the index and a re-key take are counted, for the work count,
    // and apart from them the map's own entries put in, taken out, moved by a re-key and drained,
    // which nothing prices.
    #[derive(Clone, Debug, Default)]
    pub(crate) struct Queue {
        nodes: BTreeMap<Key, node::Node>,
        order: Order,
        bounds: Option<BTreeSet<(bound::Bound, u64)>>,
        steps: u64,
        keyed: u64,
    }

    impl Queue {
        pub(crate) fn push(&mut self, node: node::Node) {
            if let Some(bounds) = self.bounds.as_mut() {
                bounds.insert(node.key());
                self.steps = self.steps.saturating_add(1);
            }
            self.nodes.insert(Queue::key(node.key(), self.order), node);
            self.keyed = self.keyed.saturating_add(1);
        }

        pub(crate) fn pop(&mut self) -> Option<node::Node> {
            let node = self.nodes.pop_first().map(|(_, node)| node)?;
            self.keyed = self.keyed.saturating_add(1);
            self.unindex(&node);

            Some(node)
        }

        // The node of this bound and creation number, while it is open.
        pub(crate) fn get(&self, named: (bound::Bound, u64)) -> Option<&node::Node> {
            self.nodes.get(&Queue::key(named, self.order))
        }

        pub(crate) fn take(&mut self, named: (bound::Bound, u64)) -> Option<node::Node> {
            let node = self.nodes.remove(&Queue::key(named, self.order))?;
            self.keyed = self.keyed.saturating_add(1);
            self.unindex(&node);

            Some(node)
        }

        pub(crate) fn len(&self) -> usize {
            self.nodes.len()
        }

        pub(crate) fn order(&self) -> Order {
            self.order
        }

        // The least bound of an open node; none when empty.
        pub(crate) fn least(&self) -> Option<bound::Bound> {
            match &self.bounds {
                Some(bounds) => bounds.first().map(|(bound, _)| *bound),
                None => self.nodes.keys().next().and_then(|key| match key {
                    Key::Best(bound, _) => Some(*bound),
                    Key::Newest(_) => None,
                }),
            }
        }

        // The queue rebuilt in `order`, with the bound index kept in every order but best-bound; each
        // node moved and indexed is a step.
        pub(crate) fn rekey(&mut self, order: Order) {
            let nodes: Vec<node::Node> = std::mem::take(&mut self.nodes).into_values().collect();
            let moved = u64::try_from(nodes.len()).unwrap_or(u64::MAX);
            self.order = order;
            self.bounds = match order {
                Order::Best => None,
                Order::Newest => Some(nodes.iter().map(node::Node::key).collect()),
            };
            self.nodes = nodes
                .into_iter()
                .map(|node| (Queue::key(node.key(), order), node))
                .collect();
            let indexed = match order {
                Order::Best => 0,
                Order::Newest => moved,
            };
            self.steps = self.steps.saturating_add(moved).saturating_add(indexed);
            self.keyed = self.keyed.saturating_add(moved.saturating_mul(2));
        }

        // The steps counted since the last call.
        pub(crate) fn take_steps(&mut self) -> u64 {
            std::mem::take(&mut self.steps)
        }

        // The map's entries counted since the last call.
        pub(crate) fn take_keyed(&mut self) -> u64 {
            std::mem::take(&mut self.keyed)
        }

        #[cfg(any(test, feature = "testing"))]
        pub(crate) fn nodes(&self) -> impl Iterator<Item = &node::Node> {
            self.nodes.values()
        }

        pub(crate) fn drain(&mut self) -> impl Iterator<Item = node::Node> + '_ {
            if let Some(bounds) = self.bounds.as_mut() {
                bounds.clear();
            }
            let drained = u64::try_from(self.nodes.len()).unwrap_or(u64::MAX);
            self.keyed = self.keyed.saturating_add(drained);
            std::mem::take(&mut self.nodes).into_values()
        }

        // The key in the queue's order of the node of this bound and creation number, which name it
        // in every order.
        fn key((bound, sequence): (bound::Bound, u64), order: Order) -> Key {
            match order {
                Order::Best => Key::Best(bound, sequence),
                Order::Newest => Key::Newest(Reverse(sequence)),
            }
        }

        fn unindex(&mut self, node: &node::Node) {
            if let Some(bounds) = self.bounds.as_mut() {
                bounds.remove(&node.key());
                self.steps = self.steps.saturating_add(1);
            }
        }
    }

    // A node's place in the queue's order: by bound, then creation number, in best-bound order; by
    // creation number, newest first, in depth-first order. Every key of one queue is of one kind.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub(crate) enum Key {
        Best(bound::Bound, u64),
        Newest(Reverse<u64>),
    }

    // Which node the queue gives next: the least bound, or the newest.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub(crate) enum Order {
        #[default]
        Best,
        Newest,
    }
}

pub(crate) mod start {
    //! LP solve starting context for pivot-cap sizing.

    use milp_core::lp::{formulation, hold};
    use milp_core::space::record;

    /// Starting context of a node LP solve used to size its pivot cap.
    ///
    /// A level root starts from the engine's current basis and sizes its cap from the full LP
    /// dimension (including rows held out by a switch); a warm node starts from a parent basis and
    /// scales from the observed mean pivots of prior warm nodes.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Start {
        /// Root LP solve sized by the formulation's total row and column count.
        Root {
            /// Combined column count, active row count, and switch-held row count.
            size: u64,
        },
        /// Warm-started node LP solve sized from prior warm-node average pivots.
        Warm {
            /// Mean pivots per warm node observed so far, or `None` before any warm node completes.
            mean: Option<u64>,
        },
    }

    impl Start {
        /// Constructs a [`Start`] from node `warmth`, accumulated `counters`, and `formulation`.
        pub fn new(
            warmth: record::Warmth,
            counters: record::Counters,
            formulation: &formulation::Formulation,
        ) -> Start {
            match warmth {
                record::Warmth::Root => Start::root(formulation),
                record::Warmth::Warm => Start::Warm {
                    mean: counters.warm_pivots().checked_div(counters.warm_nodes()),
                },
            }
        }

        /// Constructs [`Start::Root`] from the formulation's columns, active rows, and switch-held
        /// rows.
        pub fn root(formulation: &formulation::Formulation) -> Start {
            let count = |count: usize| u64::try_from(count).unwrap_or(u64::MAX);

            Start::Root {
                size: count(formulation.map().count())
                    .saturating_add(count(formulation.rows().len()))
                    .saturating_add(count(formulation.held_for(hold::Cause::Switch).count())),
            }
        }
    }
}

pub mod warm {
    //! Shared LP warm-start basis snapshots, identifiers, and retention states.

    use std::sync::Arc;

    use milp_simplex::basis;

    use crate::node::footprint;

    /// A shared LP basis snapshot with its unique tree identifier and declared byte charges.
    #[derive(Clone, Debug)]
    pub struct Warm {
        basis: Arc<basis::Snapshot>,
        id: Id,
        statuses: u64,
        weights: u64,
    }

    impl Warm {
        /// Wraps `basis` under `id` and records its declared status and weight byte charges.
        pub fn new(basis: Arc<basis::Snapshot>, id: Id) -> Warm {
            let (statuses, weights) = footprint::Footprint::warm(&basis);

            Warm {
                basis,
                id,
                statuses,
                weights,
            }
        }

        /// The underlying shared simplex basis snapshot.
        pub fn basis(&self) -> &Arc<basis::Snapshot> {
            &self.basis
        }

        /// The stable identifier used by tree memory accounting to deduplicate shared snapshots.
        pub fn id(&self) -> Id {
            self.id
        }

        /// Total declared byte charge (statuses plus weights).
        pub fn charge(&self) -> u64 {
            self.statuses.saturating_add(self.weights)
        }

        /// Declared byte charge split as `(statuses_bytes, weights_bytes)`.
        pub fn parts(&self) -> (u64, u64) {
            (self.statuses, self.weights)
        }
    }

    /// Retention state of a node's warm-start basis.
    ///
    /// A node whose basis was [`Held::Shed`] keeps whatever basis the engine already holds on a jump,
    /// while still counting as a warm-started child rather than a level root.
    #[derive(Clone, Debug)]
    pub enum Held {
        /// Level root node with no parent basis snapshot.
        Root,
        /// Shared basis snapshot retained for jumps to this node.
        Kept(Warm),
        /// Parent basis snapshot shed to save tree memory.
        Shed,
    }

    /// Stable identifier of a [`Warm`] basis snapshot within a level's tree.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Id {
        sequence: u64,
        rebase: u32,
    }

    impl Id {
        /// Builds a snapshot identifier from the creating node's `sequence` number and `rebase` count.
        pub fn new(sequence: u64, rebase: u32) -> Id {
            Id { sequence, rebase }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::lp::trail;
    use milp_core::model::value;

    use crate::node::{self, bound};

    // A node whose loop ran stays looped through a retry of its solve and a narrowing, so a node
    // runs at most one loop; a node no loop ran stays due.
    #[test]
    fn a_looped_node_stays_looped_on_its_retry() {
        let root = node::Node::root(bound::Bound::At(value::Value::from(3)), 0);
        assert_eq!(root.has_looped(), node::Looped::No);
        let retried = root
            .clone()
            .retried(bound::Bound::At(value::Value::from(4)));
        assert_eq!(retried.has_looped(), node::Looped::No);

        let ran = root
            .looped()
            .retried(bound::Bound::At(value::Value::from(5)));
        assert_eq!(ran.attempt(), node::Attempt::Retry);
        assert_eq!(ran.has_looped(), node::Looped::Yes);
        assert_eq!(
            ran.narrowed(&[], trail::Reason::Branch).has_looped(),
            node::Looped::Yes
        );
    }

    // A node raised to the bound an LP of its own proved keeps it when a later solve ends
    // unfinished at a lower bound or at none, on its retry and for its children: what a solve
    // before rows were loaded proved is not lost to the solve after.
    #[test]
    fn a_raised_node_keeps_its_bound_through_a_weaker_retry() {
        let raised = node::Node::root(bound::Bound::At(value::Value::from(3)), 0)
            .raised(bound::Bound::At(value::Value::from(7)));
        assert_eq!(raised.bound(), bound::Bound::At(value::Value::from(7)));
        assert_eq!(
            raised.clone().retried(bound::Bound::Unknown).bound(),
            bound::Bound::At(value::Value::from(7))
        );
        assert_eq!(
            raised
                .clone()
                .retried(bound::Bound::At(value::Value::from(5)))
                .bound(),
            bound::Bound::At(value::Value::from(7))
        );
        assert_eq!(
            raised
                .clone()
                .raised(bound::Bound::At(value::Value::from(6)))
                .bound(),
            bound::Bound::At(value::Value::from(7))
        );
        assert_eq!(
            raised
                .retried(bound::Bound::At(value::Value::from(9)))
                .bound(),
            bound::Bound::At(value::Value::from(9))
        );
    }
}
