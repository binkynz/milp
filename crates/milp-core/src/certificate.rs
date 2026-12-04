//! Proof-writing readings, trail steps, node-emptying explanations, and the proof [`Sink`] seam.

pub mod proof;

pub mod derivation {
    //! Exact derivations of cuts and learned rows for independent proof verification.

    use milp_simplex::bound;

    use crate::model::{column, level};
    use crate::space::node;
    use crate::{certificate, cut};

    /// Exact derivation of a cut or learned row emitted to [`certificate::Sink::derived`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Derivation {
        family: Option<cut::Family>,
        entered: Entered,
        lineage: Vec<node::NodeId>,
        steps: Vec<certificate::Step>,
        way: Way,
    }

    impl Derivation {
        /// Creates a derivation for `entered` from `family` (or `None` for a learned row) at
        /// `lineage`/`steps` proved by `way`.
        pub fn new(
            family: Option<cut::Family>,
            entered: Entered,
            lineage: Vec<node::NodeId>,
            steps: Vec<certificate::Step>,
            way: Way,
        ) -> Derivation {
            Derivation {
                family,
                entered,
                lineage,
                steps,
                way,
            }
        }

        /// Returns the cut family, or `None` for a conflict-learned row.
        pub fn family(&self) -> Option<cut::Family> {
            self.family
        }

        /// Returns the derived inequality as entered into the search.
        pub fn entered(&self) -> &Entered {
            &self.entered
        }

        /// Returns the node lineage where the row was derived (empty if global).
        pub fn lineage(&self) -> &[node::NodeId] {
            &self.lineage
        }

        /// Returns the active trail steps in force when the row was derived.
        pub fn steps(&self) -> &[certificate::Step] {
            &self.steps
        }

        /// Returns the proof method ([`Way::Split`] or [`Way::Combined`]).
        pub fn way(&self) -> &Way {
            &self.way
        }
    }

    /// One arm of a split derivation: non-negative integer weights over premises divided by `scale`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Arm {
        scale: i128,
        weights: Vec<(Premised, i128)>,
    }

    impl Arm {
        /// Creates a split arm with positive denominator `scale` and premise `weights`.
        pub fn new(scale: i128, weights: Vec<(Premised, i128)>) -> Arm {
            Arm { scale, weights }
        }

        /// Returns the positive integer scaling denominator.
        pub fn scale(&self) -> i128 {
            self.scale
        }

        /// Returns the `(Premised, weight)` pairs summed in this arm.
        pub fn weights(&self) -> &[(Premised, i128)] {
            &self.weights
        }
    }

    /// Objective cutoff premise referenced by a [`Combined`] derivation.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Cutoff {
        /// Level whose objective is bounded.
        pub level: level::Id,
        /// Upper cutoff value on the level's objective.
        pub value: i64,
    }

    impl Cutoff {
        /// Creates a cutoff premise `objective(level) <= value`.
        pub fn new(level: level::Id, value: i64) -> Cutoff {
            Cutoff { level, value }
        }
    }

    /// Weighted row-combination derivation, optionally including a level objective cutoff.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Combined {
        rows: Vec<(certificate::Named, certificate::Weight)>,
        scale: i128,
        cutoff: Option<Cutoff>,
    }

    impl Combined {
        /// Creates a combination derivation from weighted `rows`, `scale`, and optional `cutoff`.
        pub fn new(
            rows: Vec<(certificate::Named, certificate::Weight)>,
            scale: i128,
            cutoff: Option<Cutoff>,
        ) -> Combined {
            Combined {
                rows,
                scale,
                cutoff,
            }
        }

        /// Returns the weighted rows combined in this derivation.
        pub fn rows(&self) -> &[(certificate::Named, certificate::Weight)] {
            &self.rows
        }

        /// Returns the integer multiplier applied to the combination.
        pub fn scale(&self) -> i128 {
            self.scale
        }

        /// Returns the optional level objective cutoff premise used in the combination.
        pub fn cutoff(&self) -> Option<Cutoff> {
            self.cutoff
        }
    }

    /// A derived row in problem coordinates as entered into the search (`<= value` or `>= value`).
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Entered {
        terms: Vec<(column::Id, i64)>,
        side: bound::Side,
        value: i64,
    }

    impl Entered {
        /// Creates an entered inequality `terms (<= or >=) value`.
        pub fn new(terms: Vec<(column::Id, i64)>, side: bound::Side, value: i64) -> Entered {
            Entered { terms, side, value }
        }

        /// Returns the inequality's linear terms.
        pub fn terms(&self) -> &[(column::Id, i64)] {
            &self.terms
        }

        /// Returns whether the inequality is an upper (`<=`) or lower (`>=`) bound.
        pub fn side(&self) -> bound::Side {
            self.side
        }

        /// Returns the right-hand side integer value.
        pub fn value(&self) -> i64 {
            self.value
        }
    }

    /// One inequality premise weighed inside a split [`Arm`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Premised {
        /// The arm's assumed side of the integral split disjunction.
        Assumed,
        /// An active column bound (`x <= value` or `-x <= -value`).
        Column {
            /// Bounded column.
            column: column::Id,
            /// Lower or upper side of the bound.
            side: bound::Side,
            /// Integer bound value.
            value: i64,
        },
        /// A row side scaled by `divisor` (with optional integer rounding).
        Row {
            /// Referenced row.
            row: certificate::Named,
            /// Lower or upper side of the row.
            side: bound::Side,
            /// Positive divisor applied to the row's coefficients.
            divisor: i64,
            /// Resulting right-hand side integer.
            value: i64,
        },
    }

    /// Exact integer linear halfspace `terms <= rhs` in `i128` arithmetic.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Halfspace {
        terms: Vec<(column::Id, i128)>,
        rhs: i128,
    }

    impl Halfspace {
        /// Creates a halfspace `sum(terms) <= rhs`.
        pub fn new(terms: Vec<(column::Id, i128)>, rhs: i128) -> Halfspace {
            Halfspace { terms, rhs }
        }

        /// Returns the linear terms of the halfspace.
        pub fn terms(&self) -> &[(column::Id, i128)] {
            &self.terms
        }

        /// Returns the right-hand side integer bound.
        pub fn rhs(&self) -> i128 {
            self.rhs
        }
    }

    /// Two-arm integral split derivation `p * x <= beta` OR `p * x >= beta + 1` implying `row`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Split {
        disjunction: Halfspace,
        arms: [Arm; 2],
        row: Halfspace,
    }

    impl Split {
        /// Creates a split derivation from its `disjunction`, two proving `arms`, and implied `row`.
        pub fn new(disjunction: Halfspace, arms: [Arm; 2], row: Halfspace) -> Split {
            Split {
                disjunction,
                arms,
                row,
            }
        }

        /// Returns the integral disjunction halfspace `(p, beta)`.
        pub fn disjunction(&self) -> &Halfspace {
            &self.disjunction
        }

        /// Returns the two proving arms for `p * x <= beta` and `p * x >= beta + 1`.
        pub fn arms(&self) -> &[Arm; 2] {
            &self.arms
        }

        /// Returns the implied row halfspace before coefficient division.
        pub fn row(&self) -> &Halfspace {
            &self.row
        }
    }

    /// Proof structure justifying a [`Derivation`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Way {
        /// Proved by a two-arm integral split disjunction.
        Split(Split),
        /// Proved by a single weighted row combination.
        Combined(Combined),
    }
}

use milp_simplex::bound::listing;
use milp_simplex::{bound, certificate as engine_certificate, exact};

use crate::cut;
use crate::model::{column, level, objective, row};
use crate::space::{change, node, record};

/// What emptied a node's domain without solving an LP.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Crossing {
    /// A problem row's activity crossed its range or tightened `column` past its opposite bound.
    Row {
        /// Problem row that caused the crossing.
        row: row::Id,
        /// Column whose bound crossed, or `None` for direct row-range infeasibility.
        column: Option<column::Id>,
    },
    /// A derived cut or learned row crossed its range or tightened `column` past its opposite bound.
    Record {
        /// Cut or learned row reference.
        at: cut::RowRef,
        /// Column whose bound crossed, or `None` for direct row-range infeasibility.
        column: Option<column::Id>,
    },
    /// A bound step itself crossed the column's opposite side.
    Bound(Step),
}

/// Complete proof data for a node closed by propagation or bound crossing without an LP solve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Emptied {
    steps: Vec<Step>,
    crossing: Crossing,
}

impl Emptied {
    /// Creates an emptied-node explanation from trail `steps` and the final `crossing`.
    pub fn new(steps: Vec<Step>, crossing: Crossing) -> Emptied {
        Emptied { steps, crossing }
    }

    /// Returns all active bound tightenings in trail order.
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }

    /// Returns the crossing that proved the node empty.
    pub fn crossing(&self) -> Crossing {
        self.crossing
    }
}

/// Whether an LP [`Reading`] certifies a dual objective lower bound or infeasibility (Farkas ray).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Dual objective lower bound over active rows and boxes.
    Bound,
    /// Farkas infeasibility proof over active rows and boxes.
    Infeasible,
}

/// Zero-based line index in a written proof file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Line(u64);

impl Line {
    /// Wraps a raw proof line index.
    pub fn new(index: u64) -> Line {
        Line(index)
    }

    /// Returns the raw `u64` line index.
    pub fn get(self) -> u64 {
        self.0
    }

    /// Returns the next line index, or `None` on `u64` overflow.
    pub fn next(self) -> Option<Line> {
        self.0.checked_add(1).map(Line)
    }
}

/// Row referenced by a dual multiplier in an LP [`Reading`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Named {
    /// Original problem row.
    Problem(row::Id),
    /// Cut or learned row tracked by its pool/local/conflict reference.
    Record(cut::RowRef),
    /// Unrecorded cut row that cannot be named in a standalone proof.
    Cut,
}

/// Justification for a column bound tightening [`Step`] in trail order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Premise {
    /// Branching decision at the step's node depth.
    Branch,
    /// Bound propagated from an original problem row.
    Row(row::Id),
    /// Bound propagated from a derived cut or learned row record.
    Record(cut::RowRef),
    /// Reduced-cost fixing at the specified level.
    ReducedCost(level::Id),
    /// Objective-cutoff propagation at the specified level.
    Objective(level::Id),
    /// Level cap tightening at the specified level.
    Cap(level::Id),
    /// Shared bound fixing at the given index in the fixing list.
    Fixing(usize),
    /// Reason outside the problem's stated rows (e.g., clique/implication store).
    Unstated,
}

/// Claim proved by an LP [`Reading`]: target level/objective, kind, exact value, and binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Claim {
    /// Lexicographic level being solved.
    pub level: level::Id,
    /// Minimized objective evaluated.
    pub objective: objective::Id,
    /// Whether this reading proves a bound or infeasibility.
    pub kind: Kind,
    /// Exact dual bound or Farkas margin in engine units.
    pub value: exact::Value,
    /// Engine certificate binding metadata.
    pub binding: engine_certificate::Binding,
}

/// Active column box `(lower, upper)` at an LP [`Reading`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColumnBox {
    /// Problem column identifier.
    pub column: column::Id,
    /// Lower bound in force at the reading.
    pub lower: i64,
    /// Upper bound in force at the reading.
    pub upper: i64,
}

impl ColumnBox {
    /// Creates a column box entry.
    pub fn new(column: column::Id, lower: i64, upper: i64) -> ColumnBox {
        ColumnBox {
            column,
            lower,
            upper,
        }
    }
}

/// Tree and trail context in force when an LP [`Reading`] was recorded.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Context {
    /// Node lineage from tree root to the reading node (empty at level root).
    pub lineage: Vec<node::NodeId>,
    /// Bounds tightened beyond problem boxes in trail order.
    pub steps: Vec<Step>,
    /// Problem rows whose ranges came from held limits or active caps.
    pub ranges: Vec<(row::Id, Source)>,
}

/// One LP proof reading emitted to a [`Sink`] for independent proof generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reading {
    claim: Claim,
    multipliers: Vec<(Named, Weight)>,
    boxes: Vec<ColumnBox>,
    context: Context,
}

impl Reading {
    /// Creates an LP proof reading from its `claim`, dual `multipliers`, active `boxes`, and tree
    /// `context`.
    pub fn new(
        claim: Claim,
        multipliers: Vec<(Named, Weight)>,
        boxes: Vec<ColumnBox>,
        context: Context,
    ) -> Reading {
        Reading {
            claim,
            multipliers,
            boxes,
            context,
        }
    }

    /// Returns the level at which this reading was taken.
    pub fn level(&self) -> level::Id {
        self.claim.level
    }

    /// Returns the objective evaluated by this reading.
    pub fn objective(&self) -> objective::Id {
        self.claim.objective
    }

    /// Returns whether this reading proves a bound or infeasibility.
    pub fn kind(&self) -> Kind {
        self.claim.kind
    }

    /// Returns the exact value (dual bound or Farkas margin).
    pub fn value(&self) -> exact::Value {
        self.claim.value
    }

    /// Returns the engine certificate binding.
    pub fn binding(&self) -> engine_certificate::Binding {
        self.claim.binding
    }

    /// Returns the claim header bundled together.
    pub fn claim(&self) -> Claim {
        self.claim
    }

    /// Returns nonzero dual multipliers by named row.
    pub fn multipliers(&self) -> &[(Named, Weight)] {
        &self.multipliers
    }

    /// Returns the active column boxes in force at this reading.
    pub fn boxes(&self) -> &[ColumnBox] {
        &self.boxes
    }

    /// Returns the node lineage from the tree root.
    pub fn lineage(&self) -> &[node::NodeId] {
        &self.context.lineage
    }

    /// Returns active bound tightenings in trail order.
    pub fn steps(&self) -> &[Step] {
        &self.context.steps
    }

    /// Returns problem rows whose active ranges came from held limits or level caps.
    pub fn ranges(&self) -> &[(row::Id, Source)] {
        &self.context.ranges
    }
}

/// Proof-writing sink receiving LP readings, search-tree events, and derived row certificates.
pub trait Sink {
    /// Receives one LP proof [`Reading`].
    fn read(&mut self, reading: Reading);

    /// Records a binary branch splitting `parent` into two children with their branching bounds.
    fn branched(
        &mut self,
        _parent: &[node::NodeId],
        _children: [(node::NodeId, change::Change); 2],
    ) {
    }

    /// Records a closed node with its lineage, branching bound, pruning site, and optional
    /// non-LP emptying proof.
    fn closed(
        &mut self,
        _lineage: &[node::NodeId],
        _own: Option<change::Change>,
        _site: record::Site,
        _emptied: Option<Emptied>,
    ) {
    }

    /// Records an exact [`derivation::Derivation`] for a committed cut or learned row.
    fn derived(
        &mut self,
        _level: level::Id,
        _at: cut::RowRef,
        _derivation: derivation::Derivation,
    ) {
    }

    /// Records a cut or learned row committed without a checkable derivation.
    fn unstated(&mut self, _level: level::Id, _at: cut::RowRef, _family: Option<cut::Family>) {}
}

/// Source of a modified problem-row range at an LP [`Reading`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Source {
    /// Range tightened by a held earlier level.
    Held(level::Id),
    /// Range tightened by the running level's incumbent cap.
    Cap(level::Id),
}

/// One active bound tightening in trail order at an LP [`Reading`] or [`Emptied`] node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Step {
    change: change::Change,
    previous: i64,
    premise: Premise,
    depth: u32,
    start: usize,
}

impl Step {
    /// Creates a trail step recording `change`, its `previous` bound, `premise`, node `depth`,
    /// and trail `start` position.
    pub fn new(
        change: change::Change,
        previous: i64,
        premise: Premise,
        depth: u32,
        start: usize,
    ) -> Step {
        Step {
            change,
            previous,
            premise,
            depth,
            start,
        }
    }

    /// Returns the column bound change.
    pub fn change(&self) -> change::Change {
        self.change
    }

    /// Returns the bound value replaced by this step.
    pub fn previous(&self) -> i64 {
        self.previous
    }

    /// Returns the premise justifying this bound tightening.
    pub fn premise(&self) -> Premise {
        self.premise
    }

    /// Returns the search-tree depth at which this step belongs.
    pub fn depth(&self) -> u32 {
        self.depth
    }

    /// Returns the trail position whose bounds were read by `premise`.
    pub fn start(&self) -> usize {
        self.start
    }
}

/// Exact representation of a dual multiplier on one row in engine model units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Weight {
    /// Dyadic multiplier `numerator * 2^-exponent`.
    Dyadic(bound::Multiplier),
    /// Exact rational multiplier over a general denominator.
    Exact(exact::Value),
    /// Wide multi-precision multiplier entry sharing a list denominator.
    Wide(listing::Entry),
}
