//! Coordinate mappings between reduced problem columns and caller columns.

pub mod hold;
pub mod lazy;
pub mod node;
pub mod record;
pub mod validity;

/// Maps bound changes and points between a method's working problem columns and the caller's
/// canonical column space.
///
/// Default implementations are the identity mapping.
pub trait Space {
    /// Maps a bound change from working problem coordinates to caller coordinates.
    fn outward(&self, change: change::Change) -> Option<change::Change> {
        Some(change)
    }

    /// Maps a bound change from caller coordinates into working problem coordinates.
    fn inward(&self, change: change::Change) -> Option<change::Change> {
        Some(change)
    }

    /// Maps a floating-point relaxation point outward to caller coordinates.
    fn point_outward(&self, point: point::Relaxed) -> point::Relaxed {
        point
    }

    /// Maps an exact integral point outward to caller coordinates, returning `None` if it has no
    /// valid image there.
    fn exact_outward(&self, point: point::Point) -> Option<point::Point> {
        Some(point)
    }

    /// Maps an exact integral point inward from caller coordinates, returning `None` if it is
    /// incompatible with fixed or reduced columns.
    fn exact_inward(&self, point: point::Point) -> Option<point::Point> {
        Some(point)
    }
}

/// Maps an integral point of a reduced problem back into the unreduced problem's column space.
pub trait Uncrush {
    /// Lifts `point` from the reduced problem to the original problem.
    fn uncrush(&self, point: &point::Point) -> point::Point;
}

/// Identity [`Uncrush`] mapping for an unreduced problem.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Identity;

impl Uncrush for Identity {
    fn uncrush(&self, point: &point::Point) -> point::Point {
        point.clone()
    }
}

pub mod acceptor {
    //! Caller feasibility oracle seam, acceptance scope, and refusals.

    use crate::certificate::proof;
    use crate::control::{job, work};
    use crate::space::{lazy, point, solution};

    /// Caller feasibility oracle: every candidate point becomes a solution only through [`Acceptor`].
    pub trait Acceptor {
        /// Caller-defined accepted solution witness.
        type Witness;

        /// Evaluates `point`, metering any work or caller-reported entries on `meter`.
        ///
        /// Returns [`proof::Accepted`] when feasible or [`Refusal`] when rejected.
        fn accept(
            &self,
            point: &point::Point,
            meter: &mut work::Meter,
        ) -> Result<proof::Accepted<Self::Witness>, Refusal>;

        /// Like [`Acceptor::accept`], lending a [`job::Pace`] for long-running checks.
        ///
        /// If the pace stops before judgement completes, implementations return [`Refusal::unread`].
        fn accept_paced(
            &self,
            point: &point::Point,
            meter: &mut work::Meter,
            _pace: &mut job::Pace,
        ) -> Result<proof::Accepted<Self::Witness>, Refusal> {
            self.accept(point, meter)
        }

        /// Like [`Acceptor::accept_paced`], told the [`lazy::Source`] that produced `point`.
        ///
        /// Implementations that distinguish node proof obligations from heuristic proposals may
        /// override this; the default forwards to [`Acceptor::accept_paced`].
        fn accept_source(
            &self,
            point: &point::Point,
            source: lazy::Source,
            meter: &mut work::Meter,
            pace: &mut job::Pace,
        ) -> Result<proof::Accepted<Self::Witness>, Refusal> {
            let _ = source;
            self.accept_paced(point, meter, pace)
        }

        /// Computes the comparison [`solution::Rank`] of an already accepted witness.
        fn rank(&self, witness: &Self::Witness) -> solution::Rank;
    }

    /// Whether the caller's [`Acceptor`] accepts every integral point that satisfies all rows and
    /// bounds, or may refuse some.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Acceptance {
        /// Every integral point satisfying the rows and boxes is accepted; column dominance and
        /// parallel merging preserve feasibility.
        Every,
        /// The oracle may refuse points even when all rows and boxes hold; dominance/merging passes
        /// must not drop columns.
        Refusing,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    enum RefusalKind {
        #[default]
        Judged,
        Unread,
        Undecided,
    }

    /// Oracle rejection of a candidate point, or an unread/undecided outcome.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, thiserror::Error)]
    #[error("the point is refused")]
    pub struct Refusal {
        kind: RefusalKind,
    }

    impl Refusal {
        /// Creates a judged refusal.
        pub fn new() -> Refusal {
            Refusal {
                kind: RefusalKind::Judged,
            }
        }

        /// Creates an unjudged refusal indicating a lent pace stopped evaluation early.
        pub fn unread() -> Refusal {
            Refusal {
                kind: RefusalKind::Unread,
            }
        }

        /// Creates an unjudged refusal indicating completion could not decide feasibility.
        pub fn undecided() -> Refusal {
            Refusal {
                kind: RefusalKind::Undecided,
            }
        }

        /// Returns `true` when the oracle judged the point, or `false` for unread or undecided
        /// refusals.
        pub fn judged(self) -> bool {
            self.kind == RefusalKind::Judged
        }
    }
}

pub mod change {
    //! Single-column bound tightenings used across branching, trails, fixings, and certificates.

    use milp_simplex::bound;

    use crate::model::column;

    /// One bound change on a structural column: target column, lower/upper side, and new integer bound.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Change {
        column: column::Id,
        side: bound::Side,
        value: i64,
    }

    impl Change {
        /// Creates a bound change setting `column`'s `side` to `value`.
        pub fn new(column: column::Id, side: bound::Side, value: i64) -> Change {
            Change {
                column,
                side,
                value,
            }
        }

        /// Returns the target column identifier.
        pub fn column(&self) -> column::Id {
            self.column
        }

        /// Returns whether this change tightens the lower or upper side.
        pub fn side(&self) -> bound::Side {
            self.side
        }

        /// Returns the new integer bound value.
        pub fn value(&self) -> i64 {
            self.value
        }
    }
}

pub mod fixing {
    //! Validity-scoped bound fixings shared across portfolio methods.

    use crate::model::level;
    use crate::space::{change, validity};

    /// A bound [`change::Change`] paired with the [`validity::Validity`] scope over which it holds.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Fixing {
        change: change::Change,
        validity: validity::Validity,
    }

    impl Fixing {
        /// Creates a fixing with `change` and `validity`.
        pub fn new(change: change::Change, validity: validity::Validity) -> Fixing {
            Fixing { change, validity }
        }

        /// Returns the bound change.
        pub fn change(&self) -> change::Change {
            self.change
        }

        /// Returns where this fixing holds.
        pub fn validity(&self) -> validity::Validity {
            self.validity
        }

        /// Returns whether this fixing holds at `level`.
        pub fn holds(&self, level: level::Id) -> bool {
            self.validity.reach().holds_at(level)
        }
    }

    /// Read-only view of shared fixings in insertion order.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct View<'a> {
        fixings: &'a [Fixing],
    }

    impl<'a> View<'a> {
        /// Wraps a slice of fixings in insertion order.
        pub fn new(fixings: &'a [Fixing]) -> View<'a> {
            View { fixings }
        }

        /// Returns the number of fixings in the view.
        pub fn len(&self) -> usize {
            self.fixings.len()
        }

        /// Returns `true` if there are no fixings.
        pub fn is_empty(&self) -> bool {
            self.fixings.is_empty()
        }

        /// Returns the underlying slice of fixings.
        pub fn fixings(&self) -> &'a [Fixing] {
            self.fixings
        }

        /// Iterates over the bound changes starting from index `from`.
        pub fn since(&self, from: usize) -> impl Iterator<Item = change::Change> + 'a {
            self.fixings.iter().skip(from).map(Fixing::change)
        }
    }
}

pub mod method {
    //! Portfolio method seam, applicability classification, slice progress, formation, and sub-solves.

    use std::sync::Arc;

    use crate::control::{stop, work};
    use crate::invariant;
    use crate::model::{level, problem};
    use crate::space::{point, shared, start};

    /// A solver method capable of advancing or bounding a lexicographic level in deterministic slices.
    pub trait Method {
        /// Accepted witness type carried by the shared state.
        type Witness;

        /// Reports what this method can do on `level`.
        fn applicability(&self, level: level::Id) -> Applicability;

        /// Advances the method by one slice of at most `slice` scheduling work units.
        fn advance(
            &mut self,
            shared: &mut impl shared::Shared<Witness = Self::Witness>,
            slice: work::Units,
        ) -> Result<Progress, invariant::Error>;
    }

    /// Capability classification of a [`Method`] on a given lexicographic level.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Applicability {
        /// Method can both bound and prove optimality of the level.
        Exact,
        /// Method can produce valid dual bounds and incumbents, but cannot prove optimality alone.
        BoundOnly,
        /// Method cannot run on this level because of an unsupported row structure.
        Blocked(BlockReason),
        /// Method is not applicable to this level due to its own structural or size limits.
        Unsuited,
    }

    /// Row structure that blocks a method from pricing rows independently at a level.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum BlockReason {
        /// An epigraph column lifted solely by single-sided rows.
        Epigraph,
        /// Selection columns bounded by binaries summing to at most one.
        Selection,
    }

    impl BlockReason {
        /// Canonical lowercase name of this blocking reason.
        pub fn name(self) -> &'static str {
            match self {
                BlockReason::Epigraph => "epigraph",
                BlockReason::Selection => "selection",
            }
        }
    }

    /// Outcome of one [`Method::advance`] slice.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Progress {
        /// More work remains at this level.
        Working {
            /// Total scheduling work spent in this slice.
            spent: work::Units,
            /// Portion of `spent` set aside from scheduler weighting.
            apart: work::Units,
            /// Portion of `spent` spent on setup rather than search progress.
            setup: work::Units,
        },
        /// The method has no further work to perform at this level.
        Finished {
            /// Total scheduling work spent in this slice.
            spent: work::Units,
            /// Portion of `spent` set aside from scheduler weighting.
            apart: work::Units,
        },
        /// The slice stopped early with work remaining because of `cause`.
        Stopped {
            /// Total scheduling work spent in this slice.
            spent: work::Units,
            /// Portion of `spent` set aside from scheduler weighting.
            apart: work::Units,
            /// Reason execution halted.
            cause: stop::Cause,
        },
    }

    /// Result of forming a method's working problem and caller domain `A`.
    #[derive(Debug)]
    pub enum Formed<A> {
        /// Problem and domain are ready with setup reading statistics.
        Ready(Arc<problem::MipProblem>, A, Read),
        /// Problem and domain are ready alongside a carried warm-start LP basis.
        Started(Arc<problem::MipProblem>, A, Read, start::Start),
        /// Formation proved the problem unreachable (no feasible point exists).
        Unreachable,
        /// Formation halted before completion because the job stopped; proves nothing.
        Stopped,
    }

    /// Entry counts read or removed while forming a method's working problem.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Read {
        /// Entries read by the caller to form the problem.
        pub entries: u64,
        /// Nonzeros removed prior to handing the problem to the method.
        pub removed: u64,
    }

    /// Caller-side lowered problem paired with the entry count read while building it.
    pub trait Emitted {
        /// Returns the emitted [`problem::MipProblem`].
        fn problem(&self) -> &problem::MipProblem;

        /// Returns how many caller model entries were read to emit the problem.
        fn read(&self) -> u64;
    }

    /// Callback allowing heuristics or decomposition passes to run a bounded sub-MIP solve without
    /// depending directly on the search or solve crates.
    pub trait SubSolve {
        /// Solves `child` within `budget` work units, charging work into `meter`.
        fn solve(
            &self,
            child: &problem::MipProblem,
            budget: work::Units,
            meter: &mut work::Meter,
        ) -> SubSolveOutcome;
    }

    /// Outcome returned by [`SubSolve::solve`].
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum SubSolveOutcome {
        /// Found an integral candidate point accepted on the child problem (must be re-checked on the
        /// parent problem).
        Found(point::Point),
        /// No point better than the child's cutoff exists within the child's rows (steering only).
        Infeasible,
        /// Sub-solve reached its limits without concluding.
        Unsolved,
    }
}

pub mod point {
    //! Exact integral points and floating-point relaxation points indexed by column.

    use crate::model::column;

    /// An exact integral point: one `i64` value per column in canonical column order.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Point {
        values: Vec<i64>,
    }

    impl Point {
        /// Creates an integral point from values in column order.
        pub fn new(values: Vec<i64>) -> Point {
            Point { values }
        }

        /// Returns the value at `column`, or `None` if out of bounds.
        pub fn value(&self, column: column::Id) -> Option<i64> {
            self.values.get(column.slot()).copied()
        }

        /// Returns all column values as a slice.
        pub fn values(&self) -> &[i64] {
            &self.values
        }
    }

    /// A floating-point relaxation point in column order; used strictly for steering.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Relaxed {
        values: Vec<f64>,
    }

    impl Relaxed {
        /// Creates a relaxation point from floating-point values in column order.
        pub fn new(values: Vec<f64>) -> Relaxed {
            Relaxed { values }
        }

        /// Returns the floating-point value at `column`, or `None` if out of bounds.
        pub fn value(&self, column: column::Id) -> Option<f64> {
            self.values.get(column.slot()).copied()
        }

        /// Returns how many columns this relaxation point carries values for.
        pub fn width(&self) -> usize {
            self.values.len()
        }
    }
}

pub mod shared {
    //! Shared level state read and updated by portfolio methods.

    use crate::certificate::proof;
    use crate::control::{job, tally, work};
    use crate::model::{level, value};
    use crate::space::{change, fixing, hold, record, solution, validity};

    /// Shared per-level state read and updated by portfolio [`method::Method`](crate::space::method::Method)
    /// implementations.
    pub trait Shared {
        /// Accepted witness type carried by solutions.
        type Witness;

        /// Offers a solution whose point is in caller column coordinates, returning whether it
        /// improved the incumbent.
        fn offer(&mut self, solution: solution::Solution<Self::Witness>) -> Offered;

        /// Submits a proven dual bound or infeasibility certificate, returning whether the bound
        /// strictly improved.
        fn raise(&mut self, bound: proof::Proven) -> Raised;

        /// Records a bound fixing valid over `validity`.
        fn fix(&mut self, change: change::Change, validity: validity::Validity);

        /// Returns the best accepted solution found so far, if any.
        fn incumbent(&self) -> Option<&solution::Solution<Self::Witness>>;

        /// Returns the best proven dual bound at the running level, if any.
        fn bound(&self) -> Option<proof::Proven>;

        /// Returns the incumbent's value at the running level, if an incumbent exists.
        fn value(&self) -> Option<value::Value> {
            self.incumbent()
                .and_then(|incumbent| incumbent.rank().value())
        }

        /// Returns all held limits from earlier lexicographic levels.
        fn held(&self) -> &[hold::Hold];

        /// Returns `true` while the running level's objective value is not yet proved optimal or
        /// infeasible.
        fn open(&self) -> bool;

        /// Returns the running level's id and position metadata.
        fn level(&self) -> level::View;

        /// Returns the level's initial budget share for steering effort, if supplied.
        fn share(&self) -> Option<work::Units> {
            None
        }

        /// Returns remaining past-share allowance for steering effort, if bounded.
        fn beyond(&self) -> Option<work::Units> {
            None
        }

        /// Returns the enclosing [`job::Job`] for limit checking and memory accounting, if lent.
        fn job(&self) -> Option<&job::Job> {
            None
        }

        /// Returns whether setup's first-point stages ran to completion without finding an incumbent.
        fn start_failed(&self) -> bool {
            false
        }

        /// Returns the validity of a claim derived using the running level's cutoff.
        fn at_cutoff(&self) -> validity::Validity {
            self.level().at_cutoff()
        }

        /// Returns a read-only view of shared bound fixings.
        fn fixings(&self) -> fixing::View<'_>;

        /// Returns the event and trace recorder.
        fn record(&mut self) -> &mut dyn record::Recorder;

        /// Records raw work `tally` on both the recorder and any lent [`job::Job`].
        fn count(&mut self, tally: tally::Tally) {
            self.record().count(tally);
            if let Some(job) = self.job() {
                job.count(tally);
            }
        }

        /// Returns cumulative search node and warm-start counters.
        fn counters(&self) -> &record::Counters;

        /// Marks the last level's tie-breaking search resolved at the current incumbent.
        fn resolve(&mut self);
    }

    /// Result of offering a solution via [`Shared::offer`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Offered {
        /// The offered solution strictly improved the incumbent.
        Improved,
        /// The existing incumbent was kept.
        Kept,
    }

    /// Result of raising a dual bound via [`Shared::raise`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Raised {
        /// The proven dual bound strictly improved.
        Raised,
        /// The existing bound was kept.
        Kept,
    }
}

pub mod solution {
    //! Accepted primal solutions and lexicographic comparison ranks.

    use std::cmp::Ordering;

    use crate::certificate::proof;
    use crate::model::value;
    use crate::space::{self, point};

    /// A point accepted by the caller's domain, paired with its [`Rank`] and acceptance proof.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Solution<W> {
        point: point::Point,
        rank: Rank,
        proof: proof::Accepted<W>,
    }

    impl<W> Solution<W> {
        /// Creates a solution from its integral `point`, comparison `rank`, and `proof`.
        pub fn new(point: point::Point, rank: Rank, proof: proof::Accepted<W>) -> Solution<W> {
            Solution { point, rank, proof }
        }

        /// Returns the integral point.
        pub fn point(&self) -> &point::Point {
            &self.point
        }

        /// Returns the full comparison rank (smaller is better).
        pub fn rank(&self) -> &Rank {
            &self.rank
        }

        /// Returns the acceptance proof holding the caller's witness.
        pub fn proof(&self) -> &proof::Accepted<W> {
            &self.proof
        }

        /// Consumes this solution and returns its acceptance proof.
        pub fn into_proof(self) -> proof::Accepted<W> {
            self.proof
        }

        /// Consumes this solution and returns its `(point, proof)` pair.
        pub fn into_parts(self) -> (point::Point, proof::Accepted<W>) {
            (self.point, self.proof)
        }

        /// Maps the solution's point outward into caller column coordinates via `space`, returning
        /// `None` if the point has no image there.
        pub fn outward(self, space: &(impl space::Space + ?Sized)) -> Option<Solution<W>> {
            Some(Solution {
                point: space.exact_outward(self.point)?,
                ..self
            })
        }
    }

    /// Full comparison key for a point: minimized exact level values followed by maximized tie
    /// coordinate amounts (smaller `Rank` is better).
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Rank {
        levels: Vec<value::Value>,
        tie: Vec<i64>,
    }

    impl Rank {
        /// Creates a rank from level values (minimized) and tie-coordinate amounts (maximized).
        pub fn new(levels: Vec<impl Into<value::Value>>, tie: Vec<i64>) -> Rank {
            Rank {
                levels: levels.into_iter().map(Into::into).collect(),
                tie,
            }
        }

        /// Returns the exact level values in priority order.
        pub fn levels(&self) -> &[value::Value] {
            &self.levels
        }

        /// Returns the tie-breaking coordinate amounts.
        pub fn tie(&self) -> &[i64] {
            &self.tie
        }

        /// Returns the value at the latest level recorded in this rank, if any.
        pub fn value(&self) -> Option<value::Value> {
            self.levels.last().copied()
        }
    }

    impl Ord for Rank {
        fn cmp(&self, other: &Rank) -> Ordering {
            self.levels
                .cmp(&other.levels)
                .then_with(|| other.tie.cmp(&self.tie))
        }
    }

    impl PartialOrd for Rank {
        fn partial_cmp(&self, other: &Rank) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
}

pub mod start {
    //! LP warm-start basis statuses indexed by problem ids or carried by stable caller keys.

    use std::collections::BTreeMap;

    use milp_simplex::basis;

    use crate::model::{column, key, problem, row};

    /// Starting LP basis statuses for columns and row logicals, indexed by problem ids.
    ///
    /// Serves solely as a warm-start hint; omitted entries default to the engine's initial basis.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Start {
        columns: BTreeMap<column::Id, basis::Status>,
        rows: BTreeMap<row::Id, basis::Status>,
    }

    impl Start {
        /// Creates a warm-start basis from column and row logical status maps.
        pub fn new(
            columns: BTreeMap<column::Id, basis::Status>,
            rows: BTreeMap<row::Id, basis::Status>,
        ) -> Start {
            Start { columns, rows }
        }

        /// Returns the starting status for column `id`, if present.
        pub fn column(&self, id: column::Id) -> Option<basis::Status> {
            self.columns.get(&id).copied()
        }

        /// Returns the starting status for row `id`'s logical variable, if present.
        pub fn row(&self, id: row::Id) -> Option<basis::Status> {
            self.rows.get(&id).copied()
        }

        /// Iterates over all `(column::Id, basis::Status)` entries in column id order.
        pub fn columns(&self) -> impl Iterator<Item = (column::Id, basis::Status)> + '_ {
            self.columns.iter().map(|(id, status)| (*id, *status))
        }

        /// Iterates over all `(row::Id, basis::Status)` entries in row id order.
        pub fn rows(&self) -> impl Iterator<Item = (row::Id, basis::Status)> + '_ {
            self.rows.iter().map(|(id, status)| (*id, *status))
        }

        /// Returns `true` if no column or row statuses are recorded.
        pub fn is_empty(&self) -> bool {
            self.columns.is_empty() && self.rows.is_empty()
        }
    }

    /// Warm-start basis indexed by unique caller [`key::Key`]s for transfer across related problems.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Keyed {
        columns: BTreeMap<key::Key, basis::Status>,
        rows: BTreeMap<key::Key, basis::Status>,
    }

    impl Keyed {
        /// Extracts a key-indexed warm start from `start` using `problem`'s unique column/row keys.
        pub fn read(start: &Start, problem: &problem::MipProblem) -> Keyed {
            let keys = problem.keys().unique();

            Keyed {
                columns: start
                    .columns()
                    .filter_map(|(id, status)| Some((keys.column(id)?, status)))
                    .collect(),
                rows: start
                    .rows()
                    .filter_map(|(id, status)| Some((keys.row(id)?, status)))
                    .collect(),
            }
        }

        /// Projects this key-indexed basis onto `problem`'s uniquely keyed columns and rows.
        pub fn start(&self, problem: &problem::MipProblem) -> Start {
            let keys = problem.keys().unique();
            let columns = (0_u32..)
                .zip(keys.columns())
                .filter_map(|(slot, listed)| {
                    Some((column::Id::new(slot), *self.columns.get(&(*listed)?)?))
                })
                .collect();
            let rows = (0_u32..)
                .zip(keys.rows())
                .filter_map(|(slot, listed)| {
                    Some((row::Id::new(slot), *self.rows.get(&(*listed)?)?))
                })
                .collect();

            Start::new(columns, rows)
        }

        /// Returns `true` if no keyed statuses are stored.
        pub fn is_empty(&self) -> bool {
            self.columns.is_empty() && self.rows.is_empty()
        }
    }
}
