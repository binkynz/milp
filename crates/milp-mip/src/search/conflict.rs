//! Exact dual-proof conflict extraction, 1-UIP trail resolution, conflict clause database,
//! watched-literal propagation, and objective-cutoff domain tightening.
//!
//! All learned rows and clauses carry explicit [`milp_core::space::validity::Validity`] scopes
//! so cutoff-dependent or subtree-local deductions never leak across incompatible search-tree
//! regions or lexicographic objective levels.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - Joao P. Marques-Silva, Karem A. Sakallah (1999). GRASP: A search algorithm for
//!   propositional satisfiability. IEEE Transactions on Computers 48(5):506-521.
//! - Matthew W. Moskewicz, Conor F. Madigan, Ying Zhao, Lintao Zhang, Sharad Malik (2001).
//!   Chaff: Engineering an efficient SAT solver. In Proceedings of DAC 2001, ACM, pp. 530-535.
//! - Niklas Eén, Niklas Sörensson (2003). An extensible SAT-solver. In SAT 2003, Lecture Notes
//!   in Computer Science 2919, Springer, pp. 502-518.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::model::{column, level, problem, row};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain};
use milp_exact::integer;
use milp_lp::node::{self as lp_node, cuts as lp_cuts};
use milp_lp::structure;

/// Default maximum stored non-unit and unit conflict clauses (`4_096`).
pub const DEFAULT_MAX_CLAUSES: usize = 4_096;
/// Default maximum literal width of a learned conflict clause (`64`).
pub const DEFAULT_MAX_WIDTH: usize = 64;
/// Initial activity assigned to newly learned conflict clauses (`1_024`).
pub const INITIAL_ACTIVITY: u64 = 1_024;
/// Activity bump added when a watched clause propagates or conflicts (`256`).
pub const WATCH_BUMP: u64 = 256;
/// Activity bump added when a clause participates in 1-UIP resolution (`1_024`).
pub const RESOLVED_BUMP: u64 = 1_024;
/// Number of learned insertions between global clause activity halvings (`64`).
pub const DECAY_PERIOD: u64 = 64;
/// Maximum resolution backward steps in 1-UIP analysis (`256`).
pub const MAX_RESOLUTION_STEPS: usize = 256;
/// Maximum recursive clause minimization checks (`64`).
pub const MAX_MINIMIZE_STEPS: usize = 64;

/// Opaque identifier of a learned clause inside [`ConflictClauseStore`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClauseId(u32);

impl ClauseId {
    /// Creates a clause identifier from its raw `u32` slot.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw `u32` identifier.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Exact justification for a bound tightening recorded on [`DomainTrail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrailReason {
    /// Initial problem or level-entry bound.
    Root,
    /// Branching decision at the current tree depth.
    Branch,
    /// Single-row exact activity propagation from problem `row`.
    Propagation {
        /// Propagating problem row.
        row: row::Id,
    },
    /// Unit or 2-watched-literal propagation from learned clause `id`.
    Clause {
        /// Propagating conflict clause.
        id: ClauseId,
    },
    /// Active-level objective cutoff propagation `c^T x <= cutoff`.
    ObjectiveCutoff,
    /// Reduced-cost fixing valid under active level cutoff.
    ReducedCost,
    /// Globally valid fixing imported from shared state.
    GlobalFixing,
    /// Strong-branching single-side closure fixing.
    StrongProbe,
}

/// Origin classification of a column bound side inside [`DomainTrail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BoundOrigin {
    /// Exact finite bound derived from the problem or deterministic propagation/branching.
    #[default]
    Exact,
    /// Power-of-two steering bound standing in for an unbounded (`Free`) endpoint.
    Steered,
}

/// Exact-vs-steered origin state for the `(lower, upper)` endpoints of a column.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BoxOrigin {
    /// Origin of the lower bound.
    pub lower: BoundOrigin,
    /// Origin of the upper bound.
    pub upper: BoundOrigin,
}

impl BoxOrigin {
    /// Creates a [`BoxOrigin`] pair `(lower, upper)`.
    #[must_use]
    pub const fn new(lower: BoundOrigin, upper: BoundOrigin) -> Self {
        Self { lower, upper }
    }

    /// Exact finite origin on both lower and upper sides.
    pub const EXACT: Self = Self {
        lower: BoundOrigin::Exact,
        upper: BoundOrigin::Exact,
    };
}

/// One reversible bound tightening entry on [`DomainTrail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrailEntry {
    /// Target column identifier.
    pub column: column::Id,
    /// Side tightened (`Lower` or `Upper`).
    pub side: domain::Side,
    /// Previous column bounds before tightening.
    pub previous: domain::Bounds,
    /// Previous exact-vs-steered origin flags before tightening.
    pub previous_origin: BoxOrigin,
    /// New bound value on `side`.
    pub new_value: i64,
    /// Decision depth (`0` at root).
    pub depth: u32,
    /// Exact justification for this tightening.
    pub reason: TrailReason,
    /// Validity scope inherited by any clause resolving through this entry.
    pub validity: validity::Validity,
}

impl TrailEntry {
    /// Creates a [`TrailEntry`] recording one reversible bound tightening.
    #[must_use]
    pub const fn new(
        column: column::Id,
        side: domain::Side,
        previous: domain::Bounds,
        new_value: i64,
        depth: u32,
        reason: TrailReason,
        validity: validity::Validity,
    ) -> Self {
        Self {
            column,
            side,
            previous,
            previous_origin: BoxOrigin::new(BoundOrigin::Steered, BoundOrigin::Steered),
            new_value,
            depth,
            reason,
            validity,
        }
    }

    /// Sets the [`BoxOrigin`] recorded prior to this tightening.
    #[must_use]
    pub const fn with_previous_origin(mut self, previous_origin: BoxOrigin) -> Self {
        self.previous_origin = previous_origin;

        self
    }
}

/// Reversible checkpoint on [`DomainTrail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrailMark {
    len: usize,
}

/// Outcome of attempting to tighten a column bound on [`DomainTrail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TightenOutcome {
    /// Bound was strictly tightened.
    Tightened,
    /// Bound was already at least as tight.
    Unchanged,
    /// Tightening crossed the opposite bound, producing an empty domain.
    Empty,
}

/// Reversible worker-local domain trail with exact [`TrailReason`] justifications.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainTrail {
    boxes: Vec<domain::Bounds>,
    origins: Vec<BoxOrigin>,
    entries: Vec<TrailEntry>,
}

impl DomainTrail {
    /// Initializes a domain trail from `problem`'s column domains (steered if free).
    #[must_use]
    pub fn from_problem(problem: &problem::MipProblem) -> Self {
        let mut boxes = Vec::with_capacity(problem.columns().len());
        let mut origins = Vec::with_capacity(problem.columns().len());
        for (_, col) in problem.columns().iter() {
            let (lo, lo_orig) = match col.lower() {
                column::Side::Finite(v) => (domain::Endpoint::Finite(v), BoundOrigin::Exact),
                column::Side::Free => (domain::Endpoint::Free, BoundOrigin::Steered),
            };
            let (hi, hi_orig) = match col.upper() {
                column::Side::Finite(v) => (domain::Endpoint::Finite(v), BoundOrigin::Exact),
                column::Side::Free => (domain::Endpoint::Free, BoundOrigin::Steered),
            };
            boxes.push(domain::Bounds::steered(lo, hi).unwrap_or(domain::Bounds::ZERO));
            origins.push(BoxOrigin::new(lo_orig, hi_orig));
        }

        Self {
            boxes,
            origins,
            entries: Vec::new(),
        }
    }

    /// Initializes a domain trail directly from explicit column `boxes` (all marked exact).
    #[must_use]
    pub fn from_bounds(boxes: Vec<domain::Bounds>) -> Self {
        let origins = vec![BoxOrigin::EXACT; boxes.len()];
        Self {
            boxes,
            origins,
            entries: Vec::new(),
        }
    }

    /// Returns the number of tracked columns.
    #[must_use]
    pub fn num_columns(&self) -> usize {
        self.boxes.len()
    }

    /// Returns current active bounds for `col`.
    #[must_use]
    pub fn bounds(&self, col: column::Id) -> Option<domain::Bounds> {
        self.boxes.get(col.slot()).copied()
    }

    /// Returns exact-vs-steered origin flags for `col`.
    #[must_use]
    pub fn origin(&self, col: column::Id) -> Option<BoxOrigin> {
        self.origins.get(col.slot()).copied()
    }

    /// Returns `true` when `col`'s lower bound is exact (not a free-variable steering bound).
    #[must_use]
    pub fn is_lower_exact(&self, col: column::Id) -> bool {
        self.origins
            .get(col.slot())
            .is_some_and(|o| o.lower == BoundOrigin::Exact)
    }

    /// Returns `true` when `col`'s upper bound is exact (not a free-variable steering bound).
    #[must_use]
    pub fn is_upper_exact(&self, col: column::Id) -> bool {
        self.origins
            .get(col.slot())
            .is_some_and(|o| o.upper == BoundOrigin::Exact)
    }

    /// Returns all active column boxes as a slice.
    #[must_use]
    pub fn all_bounds(&self) -> &[domain::Bounds] {
        &self.boxes
    }

    /// Returns all recorded trail entries in chronological order.
    #[must_use]
    pub fn entries(&self) -> &[TrailEntry] {
        &self.entries
    }

    /// Captures a reversible checkpoint on the trail.
    #[must_use]
    pub fn mark(&self) -> TrailMark {
        TrailMark {
            len: self.entries.len(),
        }
    }

    /// Undoes all tightenings back to `mark`.
    pub fn undo(&mut self, mark: TrailMark) {
        while self.entries.len() > mark.len {
            if let Some(entry) = self.entries.pop() {
                if let Some(slot) = self.boxes.get_mut(entry.column.slot()) {
                    *slot = entry.previous;
                }
                if let Some(slot) = self.origins.get_mut(entry.column.slot()) {
                    *slot = entry.previous_origin;
                }
            }
        }
    }

    /// Tightens `col`'s `side` to `value`, recording `reason`, `depth`, and `validity`.
    pub fn tighten(
        &mut self,
        col: column::Id,
        side: domain::Side,
        value: i64,
        depth: u32,
        reason: TrailReason,
        validity_scope: validity::Validity,
    ) -> TightenOutcome {
        let Some(cur) = self.boxes.get(col.slot()).copied() else {
            return TightenOutcome::Unchanged;
        };
        let cur_origin = self
            .origins
            .get(col.slot())
            .copied()
            .unwrap_or(BoxOrigin::EXACT);
        let (new_lo, new_hi, next_origin) = match side {
            domain::Side::Lower => {
                if cur_origin.lower == BoundOrigin::Exact && value <= cur.lower() {
                    return TightenOutcome::Unchanged;
                }
                (
                    value.max(cur.lower()),
                    cur.upper(),
                    BoxOrigin::new(BoundOrigin::Exact, cur_origin.upper),
                )
            }
            domain::Side::Upper => {
                if cur_origin.upper == BoundOrigin::Exact && value >= cur.upper() {
                    return TightenOutcome::Unchanged;
                }
                (
                    cur.lower(),
                    value.min(cur.upper()),
                    BoxOrigin::new(cur_origin.lower, BoundOrigin::Exact),
                )
            }
        };
        if new_lo > new_hi {
            return TightenOutcome::Empty;
        }
        let Ok(next) = domain::Bounds::new(new_lo, new_hi) else {
            return TightenOutcome::Empty;
        };
        if let Some(slot) = self.boxes.get_mut(col.slot()) {
            *slot = next;
        }
        if let Some(slot) = self.origins.get_mut(col.slot()) {
            *slot = next_origin;
        }
        self.entries.push(
            TrailEntry::new(
                col,
                side,
                cur,
                match side {
                    domain::Side::Lower => new_lo,
                    domain::Side::Upper => new_hi,
                },
                depth,
                reason,
                validity_scope,
            )
            .with_previous_origin(cur_origin),
        );

        TightenOutcome::Tightened
    }
}

/// Atomic integer bound literal `x[column] >= value` or `x[column] <= value`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Literal {
    /// Target integer column.
    pub column: column::Id,
    /// Bound side (`Lower` for `>=`, `Upper` for `<=`).
    pub side: domain::Side,
    /// Exact integer threshold.
    pub value: i64,
}

impl Literal {
    /// Creates an integer bound literal.
    #[must_use]
    pub const fn new(column: column::Id, side: domain::Side, value: i64) -> Self {
        Self {
            column,
            side,
            value,
        }
    }

    /// Returns the logical negation of an integer bound literal (`x >= v` <-> `x <= v - 1`),
    /// returning `None` on `i64` overflow/underflow.
    #[must_use]
    pub const fn negated(self) -> Option<Self> {
        match self.side {
            domain::Side::Lower => match self.value.checked_sub(1) {
                Some(v) => Some(Self::new(self.column, domain::Side::Upper, v)),
                None => None,
            },
            domain::Side::Upper => match self.value.checked_add(1) {
                Some(v) => Some(Self::new(self.column, domain::Side::Lower, v)),
                None => None,
            },
        }
    }

    /// Evaluates this literal against `bounds` respecting exact vs steered sides.
    #[must_use]
    pub const fn evaluate(
        self,
        bounds: domain::Bounds,
        lower_exact: bool,
        upper_exact: bool,
    ) -> LiteralState {
        match self.side {
            domain::Side::Lower => {
                if lower_exact && bounds.lower() >= self.value {
                    LiteralState::Satisfied
                } else if upper_exact && bounds.upper() < self.value {
                    LiteralState::Falsified
                } else {
                    LiteralState::Open
                }
            }
            domain::Side::Upper => {
                if upper_exact && bounds.upper() <= self.value {
                    LiteralState::Satisfied
                } else if lower_exact && bounds.lower() > self.value {
                    LiteralState::Falsified
                } else {
                    LiteralState::Open
                }
            }
        }
    }
}

/// Evaluation state of a [`Literal`] under current column bounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LiteralState {
    /// Literal is already satisfied by current bounds.
    Satisfied,
    /// Literal is falsified by current bounds.
    Falsified,
    /// Literal remains undecided.
    Open,
}

/// Normalizes a disjunction of bound literals, merging duplicate `(column, side)` entries to the
/// weaker bound and returning `None` if tautological (`x <= hi || x >= lo` with `lo <= hi + 1`).
#[must_use]
pub fn normalize_disjunction(lits: Vec<Literal>) -> Option<Vec<Literal>> {
    let mut lowers: BTreeMap<column::Id, i64> = BTreeMap::new();
    let mut uppers: BTreeMap<column::Id, i64> = BTreeMap::new();

    for lit in lits {
        match lit.side {
            domain::Side::Lower => {
                lowers
                    .entry(lit.column)
                    .and_modify(|v| *v = (*v).min(lit.value))
                    .or_insert(lit.value);
            }
            domain::Side::Upper => {
                uppers
                    .entry(lit.column)
                    .and_modify(|v| *v = (*v).max(lit.value))
                    .or_insert(lit.value);
            }
        }
    }

    for (col, &lo) in &lowers {
        if let Some(&hi) = uppers.get(col)
            && i128::from(lo) <= i128::from(hi) + 1
        {
            return None;
        }
    }

    let mut out = Vec::with_capacity(lowers.len().saturating_add(uppers.len()));
    for (col, val) in lowers {
        out.push(Literal::new(col, domain::Side::Lower, val));
    }
    for (col, val) in uppers {
        out.push(Literal::new(col, domain::Side::Upper, val));
    }
    out.sort();

    Some(out)
}

/// Learned conflict clause stored in [`ConflictClauseStore`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictClause {
    /// Unique clause identifier.
    pub id: ClauseId,
    /// Normalized disjunction of bound literals.
    pub literals: Vec<Literal>,
    /// Literal Block Distance (distinct decision levels in clause, `>= 1`).
    pub lbd: u16,
    /// VSIDS-style clause activity score.
    pub activity: u64,
    /// Insertion sequence age.
    pub age: u64,
    /// Level-reach and search-region validity scope.
    pub validity: validity::Validity,
    watch0: usize,
    watch1: usize,
}

impl ConflictClause {
    /// Creates a [`ConflictClause`] with watched indices initialized to `(0, 1)`.
    #[must_use]
    pub fn new(
        id: ClauseId,
        literals: Vec<Literal>,
        lbd: u16,
        activity: u64,
        age: u64,
        validity: validity::Validity,
    ) -> Self {
        Self {
            id,
            literals,
            lbd,
            activity,
            age,
            validity,
            watch0: 0,
            watch1: 1,
        }
    }
}

/// Result of propagating [`ConflictClauseStore`] over a [`DomainTrail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClausePropagationOutcome {
    /// Fixpoint reached without contradiction.
    Holds {
        /// Number of bound tightenings applied.
        tightened: usize,
        /// Number of watched-literal inspections performed.
        steps: u64,
    },
    /// A clause became empty (contradiction) during propagation.
    Conflict {
        /// Conflicting clause identifier.
        clause: ClauseId,
        /// Watched-literal steps taken prior to conflict.
        steps: u64,
    },
}

/// Persistent deterministic conflict-clause store with 2-watched-literal propagation and
/// LBD/activity eviction.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ConflictClauseStore {
    max_clauses: usize,
    max_width: usize,
    next_id: u32,
    next_age: u64,
    learned_since_decay: u64,
    units: Vec<(ClauseId, Literal, validity::Validity)>,
    clauses: BTreeMap<ClauseId, ConflictClause>,
    watches: BTreeMap<column::Id, Vec<ClauseId>>,
    dedup: BTreeMap<Vec<Literal>, ClauseId>,
}

impl Default for ConflictClauseStore {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_CLAUSES, DEFAULT_MAX_WIDTH)
    }
}

impl ConflictClauseStore {
    /// Creates a conflict clause database bounded by `max_clauses` and `max_width`.
    #[must_use]
    pub fn new(max_clauses: usize, max_width: usize) -> Self {
        Self {
            max_clauses,
            max_width,
            next_id: 0,
            next_age: 0,
            learned_since_decay: 0,
            units: Vec::new(),
            clauses: BTreeMap::new(),
            watches: BTreeMap::new(),
            dedup: BTreeMap::new(),
        }
    }

    /// Returns the number of stored unit clauses.
    #[must_use]
    pub fn unit_count(&self) -> usize {
        self.units.len()
    }

    /// Returns the number of stored non-unit clauses.
    #[must_use]
    pub fn clause_count(&self) -> usize {
        self.clauses.len()
    }

    /// Returns a reference to stored unit clauses `(ClauseId, Literal, Validity)`.
    #[must_use]
    pub fn units(&self) -> &[(ClauseId, Literal, validity::Validity)] {
        &self.units
    }

    /// Looks up a non-unit clause by [`ClauseId`].
    #[must_use]
    pub fn get(&self, id: ClauseId) -> Option<&ConflictClause> {
        self.clauses.get(&id)
    }

    /// Inserts a normalized clause with `lbd` and `validity_scope`, deduplicating and pruning the
    /// database when capacity is reached.
    pub fn insert_with_lbd(
        &mut self,
        literals: Vec<Literal>,
        lbd: u16,
        validity_scope: validity::Validity,
        live_clauses: &BTreeSet<ClauseId>,
    ) -> Option<ClauseId> {
        if self.max_clauses == 0 {
            return None;
        }
        let norm = normalize_disjunction(literals)?;
        if norm.is_empty() || norm.len() > self.max_width {
            return None;
        }

        if let Some(&existing_id) = self.dedup.get(&norm) {
            if let Some(clause) = self.clauses.get_mut(&existing_id) {
                clause.activity = clause.activity.saturating_add(RESOLVED_BUMP);
                clause.lbd = clause.lbd.min(lbd.max(1));
                if validity_scope.region() == validity::Region::Global
                    && validity_scope.reach().covers(clause.validity.reach())
                {
                    clause.validity = validity_scope;
                }
            }
            return Some(existing_id);
        }

        if norm.len() == 1 {
            if self.units.len() >= self.max_clauses {
                return None;
            }
            let lit = norm.first().copied()?;
            let id = self.alloc_id();
            self.dedup.insert(norm, id);
            self.units.push((id, lit, validity_scope));
            return Some(id);
        }

        if self.clauses.len() >= self.max_clauses {
            self.prune_to_half(live_clauses);
        }
        if self.clauses.len() >= self.max_clauses {
            return None;
        }

        let id = self.alloc_id();
        let age = self.next_age;
        self.next_age = self.next_age.saturating_add(1);
        let c0 = norm.first().map(|l| l.column)?;
        let c1 = norm.get(1).map(|l| l.column)?;

        let clause = ConflictClause {
            id,
            literals: norm.clone(),
            lbd: lbd.max(1),
            activity: INITIAL_ACTIVITY,
            age,
            validity: validity_scope,
            watch0: 0,
            watch1: 1,
        };
        self.dedup.insert(norm, id);
        self.clauses.insert(id, clause);
        self.add_watch(c0, id);
        if c1 != c0 {
            self.add_watch(c1, id);
        }

        self.learned_since_decay = self.learned_since_decay.saturating_add(1);
        if self.learned_since_decay >= DECAY_PERIOD {
            self.learned_since_decay = 0;
            self.decay_activities();
        }

        Some(id)
    }

    /// Returns `true` when neither unit nor learned multi-literal clauses are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.units.is_empty() && self.clauses.is_empty()
    }

    /// Removes clauses whose validity no longer holds at `level` (for level transitions).
    pub fn drop_level(&mut self, level: level::Id) {
        self.retain_valid_with(|v| v.reach().holds_at(level));
    }

    /// Removes clauses and units whose [`validity::Validity`] fails `pred`, keeping `dedup`
    /// synchronized for both non-unit clauses and unit clauses.
    pub fn retain_valid_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        let mut kept_units = Vec::with_capacity(self.units.len());
        for (id, lit, val) in self.units.drain(..) {
            if pred(val) {
                kept_units.push((id, lit, val));
            } else {
                self.dedup.remove(&[lit][..]);
            }
        }
        self.units = kept_units;

        let drop_ids: Vec<ClauseId> = self
            .clauses
            .iter()
            .filter(|(_, c)| !pred(c.validity))
            .map(|(&id, _)| id)
            .collect();
        for id in drop_ids {
            self.remove_clause(id);
        }
    }

    /// Runs 2-watched-literal fixpoint propagation over `trail` for clauses valid at
    /// `(level, lineage)` up to `sweep_cap` literal inspections.
    pub fn propagate(
        &mut self,
        trail: &mut DomainTrail,
        level: level::Id,
        lineage: Option<&space_node::Lineage>,
        depth: u32,
        sweep_cap: u64,
    ) -> ClausePropagationOutcome {
        if sweep_cap == 0 {
            return ClausePropagationOutcome::Holds {
                tightened: 0,
                steps: 0,
            };
        }

        let mut steps = 0_u64;
        let mut tightened = 0_usize;
        let mut queue: VecDeque<column::Id> = VecDeque::new();
        let mut in_queue: BTreeSet<column::Id> = BTreeSet::new();

        for &(id, lit, val) in &self.units {
            if steps >= sweep_cap {
                return ClausePropagationOutcome::Holds { tightened, steps };
            }
            if !structure::is_valid_at(val, level, lineage) {
                continue;
            }
            steps = steps.saturating_add(1);
            let Some(bounds) = trail.bounds(lit.column) else {
                continue;
            };
            match lit.evaluate(
                bounds,
                trail.is_lower_exact(lit.column),
                trail.is_upper_exact(lit.column),
            ) {
                LiteralState::Satisfied => {}
                LiteralState::Falsified => {
                    return ClausePropagationOutcome::Conflict { clause: id, steps };
                }
                LiteralState::Open => {
                    match trail.tighten(
                        lit.column,
                        lit.side,
                        lit.value,
                        depth,
                        TrailReason::Clause { id },
                        val,
                    ) {
                        TightenOutcome::Empty => {
                            return ClausePropagationOutcome::Conflict { clause: id, steps };
                        }
                        TightenOutcome::Tightened => {
                            tightened = tightened.saturating_add(1);
                            if in_queue.insert(lit.column) {
                                queue.push_back(lit.column);
                            }
                        }
                        TightenOutcome::Unchanged => {}
                    }
                }
            }
        }

        if self.clauses.is_empty() {
            return ClausePropagationOutcome::Holds { tightened, steps };
        }

        for entry in trail.entries() {
            if in_queue.insert(entry.column) {
                queue.push_back(entry.column);
            }
        }
        // Also seed all watched columns if trail has no entries yet.
        if queue.is_empty() {
            for &col in self.watches.keys() {
                if in_queue.insert(col) {
                    queue.push_back(col);
                }
            }
        }

        while let Some(col) = queue.pop_front() {
            in_queue.remove(&col);
            let watch_ids = self.watches.get(&col).cloned().unwrap_or_default();
            let mut requeue_self = false;

            for cid in watch_ids {
                if steps >= sweep_cap {
                    return ClausePropagationOutcome::Holds { tightened, steps };
                }
                let Some(clause) = self.clauses.get(&cid).cloned() else {
                    continue;
                };
                if !structure::is_valid_at(clause.validity, level, lineage) {
                    continue;
                }

                let len = clause.literals.len();
                let w0 = clause.watch0.min(len.saturating_sub(1));
                let mut w1 = clause.watch1.min(len.saturating_sub(1));
                if w0 == w1 && len >= 2 {
                    w1 = (w0 + 1) % len;
                }

                let Some(lit0) = clause.literals.get(w0).copied() else {
                    continue;
                };
                let Some(lit1) = clause.literals.get(w1).copied() else {
                    continue;
                };

                steps = steps.saturating_add(2);
                let s0 = trail.bounds(lit0.column).map_or(LiteralState::Open, |b| {
                    lit0.evaluate(
                        b,
                        trail.is_lower_exact(lit0.column),
                        trail.is_upper_exact(lit0.column),
                    )
                });
                let s1 = trail.bounds(lit1.column).map_or(LiteralState::Open, |b| {
                    lit1.evaluate(
                        b,
                        trail.is_lower_exact(lit1.column),
                        trail.is_upper_exact(lit1.column),
                    )
                });
                if s0 == LiteralState::Satisfied || s1 == LiteralState::Satisfied {
                    continue;
                }

                let mut new_w0 = w0;
                let mut new_w1 = w1;
                let mut new_s0 = s0;
                let mut new_s1 = s1;

                if new_s0 == LiteralState::Falsified {
                    for idx in 0..len {
                        if idx == new_w0 || idx == new_w1 {
                            continue;
                        }
                        steps = steps.saturating_add(1);
                        if let Some(cand) = clause.literals.get(idx).copied()
                            && let Some(b) = trail.bounds(cand.column)
                        {
                            let st = cand.evaluate(
                                b,
                                trail.is_lower_exact(cand.column),
                                trail.is_upper_exact(cand.column),
                            );
                            if st != LiteralState::Falsified {
                                new_w0 = idx;
                                new_s0 = st;
                                break;
                            }
                        }
                    }
                }
                if new_s0 != LiteralState::Satisfied && new_s1 == LiteralState::Falsified {
                    for idx in 0..len {
                        if idx == new_w0 || idx == new_w1 {
                            continue;
                        }
                        steps = steps.saturating_add(1);
                        if let Some(cand) = clause.literals.get(idx).copied()
                            && let Some(b) = trail.bounds(cand.column)
                        {
                            let st = cand.evaluate(
                                b,
                                trail.is_lower_exact(cand.column),
                                trail.is_upper_exact(cand.column),
                            );
                            if st != LiteralState::Falsified {
                                new_w1 = idx;
                                new_s1 = st;
                                break;
                            }
                        }
                    }
                }

                if new_w0 != w0 || new_w1 != w1 {
                    let old_c0 = lit0.column;
                    let old_c1 = lit1.column;
                    let new_c0 = clause.literals.get(new_w0).map_or(old_c0, |l| l.column);
                    let new_c1 = clause.literals.get(new_w1).map_or(old_c1, |l| l.column);
                    if let Some(slot) = self.clauses.get_mut(&cid) {
                        slot.watch0 = new_w0;
                        slot.watch1 = new_w1;
                    }
                    if old_c0 != new_c0 && old_c0 != new_c1 {
                        self.remove_watch(old_c0, cid);
                    }
                    if old_c1 != new_c0 && old_c1 != new_c1 {
                        self.remove_watch(old_c1, cid);
                    }
                    if new_c0 != old_c0 && new_c0 != old_c1 {
                        self.add_watch(new_c0, cid);
                    }
                    if new_c1 != new_c0 && new_c1 != old_c0 && new_c1 != old_c1 {
                        self.add_watch(new_c1, cid);
                    }
                }

                if new_s0 == LiteralState::Satisfied || new_s1 == LiteralState::Satisfied {
                    continue;
                }

                match (new_s0, new_s1) {
                    (LiteralState::Falsified, LiteralState::Falsified) => {
                        if let Some(slot) = self.clauses.get_mut(&cid) {
                            slot.activity = slot.activity.saturating_add(WATCH_BUMP);
                        }
                        return ClausePropagationOutcome::Conflict { clause: cid, steps };
                    }
                    (LiteralState::Open, LiteralState::Falsified)
                    | (LiteralState::Falsified, LiteralState::Open) => {
                        if let Some(slot) = self.clauses.get_mut(&cid) {
                            slot.activity = slot.activity.saturating_add(WATCH_BUMP);
                        }
                        let unit_idx = if new_s0 == LiteralState::Open {
                            new_w0
                        } else {
                            new_w1
                        };
                        let Some(unit_lit) = clause.literals.get(unit_idx).copied() else {
                            continue;
                        };
                        match trail.tighten(
                            unit_lit.column,
                            unit_lit.side,
                            unit_lit.value,
                            depth,
                            TrailReason::Clause { id: cid },
                            clause.validity,
                        ) {
                            TightenOutcome::Empty => {
                                return ClausePropagationOutcome::Conflict { clause: cid, steps };
                            }
                            TightenOutcome::Tightened => {
                                tightened = tightened.saturating_add(1);
                                if unit_lit.column == col {
                                    requeue_self = true;
                                } else if in_queue.insert(unit_lit.column) {
                                    queue.push_back(unit_lit.column);
                                }
                            }
                            TightenOutcome::Unchanged => {}
                        }
                    }
                    _ => {}
                }
            }

            if requeue_self && in_queue.insert(col) {
                queue.push_back(col);
            }
        }

        ClausePropagationOutcome::Holds { tightened, steps }
    }

    fn alloc_id(&mut self) -> ClauseId {
        let id = ClauseId::new(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn add_watch(&mut self, col: column::Id, id: ClauseId) {
        let list = self.watches.entry(col).or_default();
        if !list.contains(&id) {
            list.push(id);
        }
    }

    fn remove_watch(&mut self, col: column::Id, id: ClauseId) {
        if let Some(list) = self.watches.get_mut(&col) {
            list.retain(|&c| c != id);
        }
    }

    fn remove_clause(&mut self, id: ClauseId) {
        if let Some(clause) = self.clauses.remove(&id) {
            self.dedup.remove(&clause.literals);
            if let Some(l0) = clause.literals.get(clause.watch0) {
                self.remove_watch(l0.column, id);
            }
            if let Some(l1) = clause.literals.get(clause.watch1) {
                self.remove_watch(l1.column, id);
            }
        }
    }

    fn decay_activities(&mut self) {
        for clause in self.clauses.values_mut() {
            clause.activity >>= 1;
        }
    }

    fn prune_to_half(&mut self, live_clauses: &BTreeSet<ClauseId>) {
        let target = (self.max_clauses / 2).min(self.max_clauses.saturating_sub(1));
        let pin_cap = self.max_clauses / 2;

        let mut pinned_live = 0_usize;
        let mut pinned: Vec<&ConflictClause> = Vec::new();
        let mut removable: Vec<&ConflictClause> = Vec::new();

        for clause in self.clauses.values() {
            let is_pinned = clause.literals.len() <= 3 || clause.lbd <= 2;
            if live_clauses.contains(&clause.id) {
                if is_pinned {
                    pinned_live = pinned_live.saturating_add(1);
                }
                continue;
            }
            if is_pinned {
                pinned.push(clause);
            } else {
                removable.push(clause);
            }
        }

        removable.sort_by(|a, b| {
            b.lbd
                .cmp(&a.lbd)
                .then_with(|| a.activity.cmp(&b.activity))
                .then_with(|| a.age.cmp(&b.age))
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut evict_ids = Vec::new();
        let mut remaining = self.clauses.len();
        for clause in removable {
            if remaining <= target {
                break;
            }
            evict_ids.push(clause.id);
            remaining = remaining.saturating_sub(1);
        }

        if remaining > target {
            pinned.sort_by(|a, b| {
                a.lbd
                    .cmp(&b.lbd)
                    .then_with(|| a.literals.len().cmp(&b.literals.len()))
                    .then_with(|| b.activity.cmp(&a.activity))
                    .then_with(|| b.age.cmp(&a.age))
                    .then_with(|| a.id.cmp(&b.id))
            });
            let keep_pinned = pin_cap.saturating_sub(pinned_live);
            for clause in pinned.into_iter().skip(keep_pinned).rev() {
                if remaining <= target {
                    break;
                }
                evict_ids.push(clause.id);
                remaining = remaining.saturating_sub(1);
            }
        }

        for id in evict_ids {
            self.remove_clause(id);
        }
    }
}

/// Validated conflict row extracted from an exact [`lp_node::NodeFarkas`] certificate.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnedConflictRow {
    /// Sparse `(column, coefficient)` terms for `sum(terms) <= upper`.
    pub terms: Vec<(column::Id, i64)>,
    /// Exact integer upper bound.
    pub upper: i64,
    /// Exact validity scope (`Region::Global` required).
    pub validity: validity::Validity,
}

impl LearnedConflictRow {
    /// Creates a [`LearnedConflictRow`].
    #[must_use]
    pub fn new(terms: Vec<(column::Id, i64)>, upper: i64, validity: validity::Validity) -> Self {
        Self {
            terms,
            upper,
            validity,
        }
    }
}

/// Seed conflict handed to 1-UIP resolution.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConflictSeed {
    /// Contradiction from an existing conflict clause falsified at current depth.
    Clause(ClauseId),
    /// Contradiction on a problem row whose activity misses its range under current boxes.
    Row(row::Id),
    /// Direct negation of falsified integer premises `(col, side, val)` at current depth.
    Premises(Vec<Literal>),
}

/// Result of 1-UIP conflict analysis.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolutionOutcome {
    /// Learned conflict clause id if inserted into [`ConflictClauseStore`].
    pub learned_clause: Option<ClauseId>,
    /// Columns appearing in the learned clause (used to bump branching conflict scores).
    pub learned_columns: Vec<column::Id>,
    /// Derived LBD of the learned clause.
    pub lbd: u16,
    /// Deterministic resolution steps taken.
    pub steps: usize,
}

impl ResolutionOutcome {
    /// Creates a [`ResolutionOutcome`].
    #[must_use]
    pub fn new(
        learned_clause: Option<ClauseId>,
        learned_columns: Vec<column::Id>,
        lbd: u16,
        steps: usize,
    ) -> Self {
        Self {
            learned_clause,
            learned_columns,
            lbd,
            steps,
        }
    }
}

/// Stateless exact conflict analysis helpers (Farkas extraction, 1-UIP resolution, and
/// objective-cutoff propagation).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConflictAnalyzer;

impl ConflictAnalyzer {
    /// Creates a [`ConflictAnalyzer`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Extracts a globally valid integer conflict row from an exact [`lp_node::NodeFarkas`]
    /// certificate, returning `None` if validity is local or scaling exceeds `i64`.
    #[must_use]
    pub fn analyze_farkas(
        farkas: &lp_node::NodeFarkas,
        problem: &problem::MipProblem,
        level: level::Id,
        lineage: &space_node::Lineage,
        max_support: usize,
    ) -> Option<(LearnedConflictRow, Vec<column::Id>)> {
        let validity_scope = farkas.proof.validity();
        if validity_scope.region() != validity::Region::Global
            || !structure::is_valid_at(validity_scope, level, Some(lineage))
        {
            return None;
        }

        // Scale rational Farkas multipliers to exact BigInt integers and sum problem rows.
        let mut common_den = BigInt::from(1_i64);
        for (origin, mult) in &farkas.multipliers {
            if mult.is_zero() || !matches!(origin, lp_cuts::NodeRowOrigin::Problem(_)) {
                return None;
            }
            let r = mult.to_big_rational();
            let d = r.denom();
            if !(&common_den % d).is_zero() {
                let g = gcd_bigint(&common_den, d);
                common_den = (&common_den / g) * d;
            }
        }

        let mut acc: BTreeMap<column::Id, BigInt> = BTreeMap::new();
        let mut rhs = BigInt::from(0_i64);
        for (origin, mult) in &farkas.multipliers {
            let lp_cuts::NodeRowOrigin::Problem(row_id) = origin else {
                return None;
            };
            let row_def = problem.rows().get(*row_id)?;
            let r = mult.to_big_rational();
            let int_mult = (&common_den / r.denom()) * r.numer();
            if int_mult.is_zero() {
                continue;
            }
            let (lo, hi) = row_def.bounds();
            let row_rhs = if int_mult.is_positive() { lo? } else { hi? };
            let neg_mult = -int_mult;
            rhs += &neg_mult * BigInt::from(row_rhs);
            for &(col, coeff) in row_def.terms() {
                let delta = &neg_mult * BigInt::from(coeff);
                let entry = acc.entry(col).or_insert_with(|| BigInt::from(0_i64));
                *entry += delta;
            }
        }

        acc.retain(|col, coeff| {
            if coeff.is_zero() {
                return false;
            }
            let is_cont = problem
                .columns()
                .get(*col)
                .is_some_and(|c| c.integrality() == column::Integrality::Continuous);
            if is_cont {
                // Eliminate continuous variables using root bounds if finite; fail closed if free.
                let Some(col_def) = problem.columns().get(*col) else {
                    return true;
                };
                let bound = if coeff.is_positive() {
                    col_def.lower().finite()
                } else {
                    col_def.upper().finite()
                };
                if let Some(b) = bound {
                    rhs -= &*coeff * BigInt::from(b);
                    return false;
                }
            }
            true
        });

        if acc.is_empty() || acc.len() > max_support {
            return None;
        }

        let mut g = BigInt::from(0_i64);
        for coeff in acc.values() {
            let abs = coeff.abs();
            g = if g.is_zero() {
                abs
            } else {
                gcd_bigint(&g, &abs)
            };
        }
        if g.is_zero() {
            return None;
        }

        let all_int = acc.keys().all(|c| {
            problem
                .columns()
                .get(*c)
                .is_some_and(|d| d.integrality() == column::Integrality::Integer)
        });
        let final_rhs = if all_int {
            floor_div_bigint(&rhs, &g)
        } else {
            let g_all = gcd_bigint(&g, &rhs.abs());
            g = g_all.clone();
            &rhs / &g_all
        };

        let upper = final_rhs.to_i64()?;
        let mut terms = Vec::with_capacity(acc.len());
        let mut cols = Vec::with_capacity(acc.len());
        for (col, coeff) in acc {
            let reduced = (&coeff / &g).to_i64()?;
            if reduced != 0 && domain::Coefficient::admits(i128::from(reduced)) {
                terms.push((col, reduced));
                cols.push(col);
            } else if reduced != 0 {
                return None;
            }
        }
        if terms.is_empty() {
            return None;
        }

        Some((
            LearnedConflictRow {
                terms,
                upper,
                validity: validity_scope,
            },
            cols,
        ))
    }

    /// Performs bounded 1-UIP resolution over `trail` at `depth > 0`, inserting the learned
    /// conflict clause into `clauses` and returning learned columns for conflict bumping.
    pub fn resolve_1uip(
        problem: &problem::MipProblem,
        trail: &DomainTrail,
        seed: ConflictSeed,
        depth: u32,
        level: level::Id,
        clauses: &mut ConflictClauseStore,
        live_clauses: &BTreeSet<ClauseId>,
    ) -> ResolutionOutcome {
        if depth == 0 {
            return ResolutionOutcome {
                learned_clause: None,
                learned_columns: Vec::new(),
                lbd: 0,
                steps: 0,
            };
        }

        let entries = trail.entries();
        let level_start = entries
            .iter()
            .position(|e| e.depth >= depth)
            .unwrap_or(entries.len());

        let mut premises: BTreeMap<(column::Id, domain::Side), i64> = BTreeMap::new();
        let mut scope = problem.validity();

        match seed {
            ConflictSeed::Clause(cid) => {
                let Some(clause) = clauses.get(cid) else {
                    return ResolutionOutcome {
                        learned_clause: None,
                        learned_columns: Vec::new(),
                        lbd: 0,
                        steps: 0,
                    };
                };
                scope = match scope.join(clause.validity) {
                    Some(v) => v,
                    None => return empty_resolution(),
                };
                for &lit in &clause.literals {
                    let Some(neg) = lit.negated() else {
                        return empty_resolution();
                    };
                    insert_premise(&mut premises, neg);
                }
            }
            ConflictSeed::Row(row_id) => {
                let Some(row_def) = problem.rows().get(row_id) else {
                    return empty_resolution();
                };
                if !explain_row_contradiction(row_def, trail, &mut premises) {
                    return empty_resolution();
                }
            }
            ConflictSeed::Premises(lits) => {
                for lit in lits {
                    insert_premise(&mut premises, lit);
                }
            }
        }

        if premises.is_empty() || premises.len() > DEFAULT_MAX_WIDTH.saturating_mul(4) {
            return empty_resolution();
        }

        let mut steps = 0_usize;
        let mut cursor = entries.len();
        let mut sim_boxes = trail.all_bounds().to_vec();
        let mut sim_origins: Vec<BoxOrigin> = (0..trail.num_columns())
            .map(|slot| {
                let col = column::Id::new(u32::try_from(slot).unwrap_or(u32::MAX));
                trail.origin(col).unwrap_or(BoxOrigin::EXACT)
            })
            .collect();

        while count_at_current_depth(&premises, entries, level_start) > 1
            && cursor > level_start
            && steps < MAX_RESOLUTION_STEPS
        {
            cursor = cursor.saturating_sub(1);
            let Some(item) = entries.get(cursor).copied() else {
                break;
            };
            if let Some(slot) = sim_boxes.get_mut(item.column.slot()) {
                *slot = item.previous;
            }
            if let Some(slot) = sim_origins.get_mut(item.column.slot()) {
                *slot = item.previous_origin;
            }

            let Some(&req_val) = premises.get(&(item.column, item.side)) else {
                continue;
            };
            let met_before = match item.side {
                domain::Side::Lower => {
                    item.previous_origin.lower == BoundOrigin::Exact
                        && item.previous.lower() >= req_val
                }
                domain::Side::Upper => {
                    item.previous_origin.upper == BoundOrigin::Exact
                        && item.previous.upper() <= req_val
                }
            };
            let met_after = match item.side {
                domain::Side::Lower => item.new_value >= req_val,
                domain::Side::Upper => item.new_value <= req_val,
            };
            if met_before || !met_after {
                continue;
            }

            // Cannot resolve past branching decisions or cutoff-only steps unless we have row/clause.
            let mut antecedent_premises: BTreeMap<(column::Id, domain::Side), i64> =
                BTreeMap::new();
            let resolved = match item.reason {
                TrailReason::Propagation { row: r_id } => {
                    if let Some(r_def) = problem.rows().get(r_id) {
                        let is_target_int = problem
                            .columns()
                            .get(item.column)
                            .is_some_and(|c| c.integrality() == column::Integrality::Integer);
                        explain_row_implication(
                            r_def,
                            &sim_boxes,
                            &sim_origins,
                            RowTarget {
                                column: item.column,
                                side: item.side,
                                value: req_val,
                                is_int: is_target_int,
                            },
                            &mut antecedent_premises,
                        )
                    } else {
                        false
                    }
                }
                TrailReason::Clause { id: cid } => {
                    if let Some(clause) = clauses.get(cid) {
                        if let Some(joined) = scope.join(clause.validity) {
                            let mut all_negated = true;
                            for &lit in &clause.literals {
                                if lit.column == item.column && lit.side == item.side {
                                    continue;
                                }
                                if let Some(neg) = lit.negated() {
                                    insert_premise(&mut antecedent_premises, neg);
                                } else {
                                    all_negated = false;
                                    break;
                                }
                            }
                            if all_negated {
                                scope = joined;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
                _ => false,
            };

            if !resolved {
                continue;
            }
            if let Some(joined) = scope.join(item.validity) {
                scope = joined;
            } else {
                return empty_resolution();
            }
            if !scope.reach().holds_at(level) {
                return empty_resolution();
            }

            premises.remove(&(item.column, item.side));
            for ((c, s), v) in antecedent_premises {
                insert_premise(&mut premises, Literal::new(c, s, v));
            }
            steps = steps.saturating_add(1);
            if premises.len() > DEFAULT_MAX_WIDTH.saturating_mul(4) {
                return empty_resolution();
            }
        }

        // Clause minimization over earlier-level premises using direct trail clause antecedents.
        if premises.len() > 1 && level_start > 0 {
            let earlier_keys: Vec<(column::Id, domain::Side)> = premises
                .keys()
                .copied()
                .filter(|&(c, s)| !is_premise_at_current(c, s, entries, level_start))
                .collect();
            let mut min_checks = 0_usize;
            for key in earlier_keys {
                if min_checks >= MAX_MINIMIZE_STEPS {
                    break;
                }
                min_checks = min_checks.saturating_add(1);
                let Some(val) = premises.get(&key).copied() else {
                    continue;
                };
                if is_redundant_clause_premise(
                    Literal::new(key.0, key.1, val),
                    entries,
                    level_start,
                    clauses,
                    &premises,
                    &mut scope,
                    level,
                ) {
                    premises.remove(&key);
                }
            }
        }

        let mut clause_lits = Vec::with_capacity(premises.len());
        let mut distinct_depths: BTreeSet<u32> = BTreeSet::new();
        let mut learned_columns = Vec::with_capacity(premises.len());
        for ((col, side), val) in premises {
            let Some(neg) = Literal::new(col, side, val).negated() else {
                return empty_resolution();
            };
            clause_lits.push(neg);
            learned_columns.push(col);
            let p_depth = premise_depth(col, side, val, entries);
            if p_depth > 0 {
                distinct_depths.insert(p_depth);
            }
        }
        learned_columns.sort();
        learned_columns.dedup();

        let lbd = u16::try_from(distinct_depths.len().max(1)).unwrap_or(u16::MAX);
        let learned_clause = clauses.insert_with_lbd(clause_lits, lbd, scope, live_clauses);

        ResolutionOutcome {
            learned_clause,
            learned_columns,
            lbd,
            steps,
        }
    }

    /// Runs an exact `i128` single-sweep objective-cutoff tightening `c^T x <= cutoff_rhs`
    /// over `trail`.
    pub fn propagate_objective_cutoff(
        problem: &problem::MipProblem,
        active_level: level::Id,
        cutoff_rhs: i128,
        depth: u32,
        trail: &mut DomainTrail,
        clock: &mut clock::WorkClock,
    ) -> TightenOutcome {
        let Some(lvl) = problem.objectives().level(active_level) else {
            return TightenOutcome::Unchanged;
        };
        let Some(obj) = problem.objectives().objective(lvl.objective()) else {
            return TightenOutcome::Unchanged;
        };
        let Some(linear_cutoff) = cutoff_rhs.checked_sub(lvl.offset()) else {
            return TightenOutcome::Unchanged;
        };
        let terms = obj.terms();
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(terms.len()).unwrap_or(u64::MAX),
        );

        let mut least = 0_i128;
        for &(col, coeff) in terms {
            if coeff == 0 {
                continue;
            }
            let Some(b) = trail.bounds(col) else {
                return TightenOutcome::Unchanged;
            };
            let (bound_val, exact) = if coeff > 0 {
                (b.lower(), trail.is_lower_exact(col))
            } else {
                (b.upper(), trail.is_upper_exact(col))
            };
            if !exact {
                return TightenOutcome::Unchanged;
            }
            let Some(c_val) = i128::from(coeff).checked_mul(i128::from(bound_val)) else {
                return TightenOutcome::Unchanged;
            };
            let Some(next) = least.checked_add(c_val) else {
                return TightenOutcome::Unchanged;
            };
            least = next;
        }

        if least > linear_cutoff {
            return TightenOutcome::Empty;
        }

        let scope = level::View::new(active_level, lvl.position()).at_cutoff();
        let mut any_tightened = false;

        for &(col, coeff) in terms {
            if coeff == 0 {
                continue;
            }
            let Some(col_def) = problem.columns().get(col) else {
                continue;
            };
            let Some(b) = trail.bounds(col) else {
                continue;
            };
            let min_term = if coeff > 0 {
                i128::from(coeff).saturating_mul(i128::from(b.lower()))
            } else {
                i128::from(coeff).saturating_mul(i128::from(b.upper()))
            };
            let Some(room) = linear_cutoff.checked_sub(least.saturating_sub(min_term)) else {
                continue;
            };
            let is_int = col_def.integrality() == column::Integrality::Integer;

            if coeff > 0 {
                let c128 = i128::from(coeff);
                let new_ub = if is_int {
                    room.div_euclid(c128)
                } else {
                    (room + c128 - 1).div_euclid(c128)
                };
                if let Ok(ub64) = i64::try_from(new_ub)
                    && domain::Bounds::admits(i128::from(ub64))
                {
                    match trail.tighten(
                        col,
                        domain::Side::Upper,
                        ub64,
                        depth,
                        TrailReason::ObjectiveCutoff,
                        scope,
                    ) {
                        TightenOutcome::Empty => return TightenOutcome::Empty,
                        TightenOutcome::Tightened => any_tightened = true,
                        TightenOutcome::Unchanged => {}
                    }
                }
            } else {
                let c128 = i128::from(coeff).abs();
                let new_lb = if is_int {
                    -room.div_euclid(c128)
                } else {
                    -(room + c128 - 1).div_euclid(c128)
                };
                if let Ok(lb64) = i64::try_from(new_lb)
                    && domain::Bounds::admits(i128::from(lb64))
                {
                    match trail.tighten(
                        col,
                        domain::Side::Lower,
                        lb64,
                        depth,
                        TrailReason::ObjectiveCutoff,
                        scope,
                    ) {
                        TightenOutcome::Empty => return TightenOutcome::Empty,
                        TightenOutcome::Tightened => any_tightened = true,
                        TightenOutcome::Unchanged => {}
                    }
                }
            }
        }

        if any_tightened {
            TightenOutcome::Tightened
        } else {
            TightenOutcome::Unchanged
        }
    }
}

fn empty_resolution() -> ResolutionOutcome {
    ResolutionOutcome {
        learned_clause: None,
        learned_columns: Vec::new(),
        lbd: 0,
        steps: 0,
    }
}

fn insert_premise(premises: &mut BTreeMap<(column::Id, domain::Side), i64>, lit: Literal) {
    premises
        .entry((lit.column, lit.side))
        .and_modify(|v| match lit.side {
            domain::Side::Lower => *v = (*v).max(lit.value),
            domain::Side::Upper => *v = (*v).min(lit.value),
        })
        .or_insert(lit.value);
}

fn is_premise_at_current(
    col: column::Id,
    side: domain::Side,
    entries: &[TrailEntry],
    level_start: usize,
) -> bool {
    entries
        .get(level_start..)
        .is_some_and(|slice| slice.iter().any(|e| e.column == col && e.side == side))
}

fn count_at_current_depth(
    premises: &BTreeMap<(column::Id, domain::Side), i64>,
    entries: &[TrailEntry],
    level_start: usize,
) -> usize {
    premises
        .keys()
        .filter(|&&(col, side)| is_premise_at_current(col, side, entries, level_start))
        .count()
}

fn premise_depth(col: column::Id, side: domain::Side, val: i64, entries: &[TrailEntry]) -> u32 {
    for entry in entries.iter().rev() {
        if entry.column == col && entry.side == side {
            let met = match side {
                domain::Side::Lower => entry.new_value >= val,
                domain::Side::Upper => entry.new_value <= val,
            };
            if met {
                return entry.depth;
            }
        }
    }

    0
}

fn is_redundant_clause_premise(
    target: Literal,
    entries: &[TrailEntry],
    level_start: usize,
    clauses: &ConflictClauseStore,
    premises: &BTreeMap<(column::Id, domain::Side), i64>,
    scope: &mut validity::Validity,
    level: level::Id,
) -> bool {
    let key = (target.column, target.side);
    let val = target.value;
    let Some(slice) = entries.get(..level_start) else {
        return false;
    };
    for entry in slice.iter().rev() {
        if entry.column != key.0 || entry.side != key.1 {
            continue;
        }
        let met = match key.1 {
            domain::Side::Lower => entry.new_value >= val,
            domain::Side::Upper => entry.new_value <= val,
        };
        if !met {
            continue;
        }
        if let TrailReason::Clause { id } = entry.reason
            && let Some(clause) = clauses.get(id)
        {
            let Some(joined) = scope
                .join(clause.validity)
                .and_then(|s| s.join(entry.validity))
            else {
                return false;
            };
            if !joined.reach().holds_at(level) {
                return false;
            }
            let redundant = clause.literals.iter().all(|lit| {
                if lit.column == key.0 && lit.side == key.1 {
                    return true;
                }
                lit.negated()
                    .and_then(|neg| premises.get(&(neg.column, neg.side)).map(|&v| (neg, v)))
                    .is_some_and(|(neg, pv)| match neg.side {
                        domain::Side::Lower => pv >= neg.value,
                        domain::Side::Upper => pv <= neg.value,
                    })
            });
            if redundant {
                *scope = joined;
                return true;
            }
            return false;
        }
        return false;
    }

    false
}

fn explain_row_contradiction(
    row_def: &row::Row,
    trail: &DomainTrail,
    out: &mut BTreeMap<(column::Id, domain::Side), i64>,
) -> bool {
    let (lo, hi) = row_def.bounds();
    if let Some(upper) = hi {
        let mut min_act = 0_i128;
        let mut ok = true;
        for &(col, coeff) in row_def.terms() {
            if coeff == 0 {
                continue;
            }
            let Some(b) = trail.bounds(col) else {
                ok = false;
                break;
            };
            let (v, exact) = if coeff > 0 {
                (b.lower(), trail.is_lower_exact(col))
            } else {
                (b.upper(), trail.is_upper_exact(col))
            };
            if !exact {
                ok = false;
                break;
            }
            if let Some(p) = i128::from(coeff).checked_mul(i128::from(v))
                && let Some(sum) = min_act.checked_add(p)
            {
                min_act = sum;
            } else {
                ok = false;
                break;
            }
        }
        if ok && min_act > i128::from(upper) {
            for &(col, coeff) in row_def.terms() {
                if coeff != 0
                    && let Some(b) = trail.bounds(col)
                {
                    if coeff > 0 {
                        insert_premise(out, Literal::new(col, domain::Side::Lower, b.lower()));
                    } else {
                        insert_premise(out, Literal::new(col, domain::Side::Upper, b.upper()));
                    }
                }
            }
            return true;
        }
    }
    if let Some(lower) = lo {
        let mut max_act = 0_i128;
        let mut ok = true;
        for &(col, coeff) in row_def.terms() {
            if coeff == 0 {
                continue;
            }
            let Some(b) = trail.bounds(col) else {
                ok = false;
                break;
            };
            let (v, exact) = if coeff > 0 {
                (b.upper(), trail.is_upper_exact(col))
            } else {
                (b.lower(), trail.is_lower_exact(col))
            };
            if !exact {
                ok = false;
                break;
            }
            if let Some(p) = i128::from(coeff).checked_mul(i128::from(v))
                && let Some(sum) = max_act.checked_add(p)
            {
                max_act = sum;
            } else {
                ok = false;
                break;
            }
        }
        if ok && max_act < i128::from(lower) {
            for &(col, coeff) in row_def.terms() {
                if coeff != 0
                    && let Some(b) = trail.bounds(col)
                {
                    if coeff > 0 {
                        insert_premise(out, Literal::new(col, domain::Side::Upper, b.upper()));
                    } else {
                        insert_premise(out, Literal::new(col, domain::Side::Lower, b.lower()));
                    }
                }
            }
            return true;
        }
    }

    false
}

struct RowTarget {
    column: column::Id,
    side: domain::Side,
    value: i64,
    is_int: bool,
}

fn explain_row_implication(
    row_def: &row::Row,
    boxes: &[domain::Bounds],
    origins: &[BoxOrigin],
    target: RowTarget,
    out: &mut BTreeMap<(column::Id, domain::Side), i64>,
) -> bool {
    let target_col = target.column;
    let target_side = target.side;
    let target_val = target.value;
    let is_target_int = target.is_int;
    let target_coeff = row_def
        .terms()
        .iter()
        .find(|&&(c, coeff)| c == target_col && coeff != 0)
        .map(|&(_, coeff)| coeff);
    let Some(a_t) = target_coeff else {
        return false;
    };
    let (lo, hi) = row_def.bounds();

    // Check upper row: sum a_j x_j <= upper.
    let upper_matches_side = matches!(
        (target_side, a_t > 0),
        (domain::Side::Upper, true) | (domain::Side::Lower, false)
    );
    if upper_matches_side && let Some(upper) = hi {
        let mut min_other = 0_i128;
        let mut ok = true;
        for &(col, coeff) in row_def.terms() {
            if col == target_col || coeff == 0 {
                continue;
            }
            let (Some(b), Some(orig)) = (
                boxes.get(col.slot()).copied(),
                origins.get(col.slot()).copied(),
            ) else {
                ok = false;
                break;
            };
            let (v, exact) = if coeff > 0 {
                (b.lower(), orig.lower == BoundOrigin::Exact)
            } else {
                (b.upper(), orig.upper == BoundOrigin::Exact)
            };
            if !exact {
                ok = false;
                break;
            }
            if let Some(p) = i128::from(coeff).checked_mul(i128::from(v))
                && let Some(sum) = min_other.checked_add(p)
            {
                min_other = sum;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let proves = if is_target_int {
                let adj = match target_side {
                    domain::Side::Upper => i128::from(target_val).checked_add(1),
                    domain::Side::Lower => i128::from(target_val).checked_sub(1),
                };
                adj.and_then(|v| i128::from(a_t).checked_mul(v))
                    .and_then(|t| min_other.checked_add(t))
                    .is_some_and(|lhs| lhs > i128::from(upper))
            } else {
                i128::from(a_t)
                    .checked_mul(i128::from(target_val))
                    .and_then(|t| min_other.checked_add(t))
                    .is_some_and(|lhs| lhs >= i128::from(upper))
            };
            if proves {
                for &(col, coeff) in row_def.terms() {
                    if col == target_col || coeff == 0 {
                        continue;
                    }
                    if let Some(b) = boxes.get(col.slot()).copied() {
                        if coeff > 0 {
                            insert_premise(out, Literal::new(col, domain::Side::Lower, b.lower()));
                        } else {
                            insert_premise(out, Literal::new(col, domain::Side::Upper, b.upper()));
                        }
                    }
                }
                let _ = Ordering::Equal;
                return true;
            }
        }
    }

    // Check lower row: sum a_j x_j >= lower.
    let lower_matches_side = matches!(
        (target_side, a_t > 0),
        (domain::Side::Lower, true) | (domain::Side::Upper, false)
    );
    if lower_matches_side && let Some(lower) = lo {
        let mut max_other = 0_i128;
        let mut ok = true;
        for &(col, coeff) in row_def.terms() {
            if col == target_col || coeff == 0 {
                continue;
            }
            let (Some(b), Some(orig)) = (
                boxes.get(col.slot()).copied(),
                origins.get(col.slot()).copied(),
            ) else {
                ok = false;
                break;
            };
            let (v, exact) = if coeff > 0 {
                (b.upper(), orig.upper == BoundOrigin::Exact)
            } else {
                (b.lower(), orig.lower == BoundOrigin::Exact)
            };
            if !exact {
                ok = false;
                break;
            }
            if let Some(p) = i128::from(coeff).checked_mul(i128::from(v))
                && let Some(sum) = max_other.checked_add(p)
            {
                max_other = sum;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let proves = if is_target_int {
                let adj = match target_side {
                    domain::Side::Upper => i128::from(target_val).checked_add(1),
                    domain::Side::Lower => i128::from(target_val).checked_sub(1),
                };
                adj.and_then(|v| i128::from(a_t).checked_mul(v))
                    .and_then(|t| max_other.checked_add(t))
                    .is_some_and(|lhs| lhs < i128::from(lower))
            } else {
                i128::from(a_t)
                    .checked_mul(i128::from(target_val))
                    .and_then(|t| max_other.checked_add(t))
                    .is_some_and(|lhs| lhs <= i128::from(lower))
            };
            if proves {
                for &(col, coeff) in row_def.terms() {
                    if col == target_col || coeff == 0 {
                        continue;
                    }
                    if let Some(b) = boxes.get(col.slot()).copied() {
                        if coeff > 0 {
                            insert_premise(out, Literal::new(col, domain::Side::Upper, b.upper()));
                        } else {
                            insert_premise(out, Literal::new(col, domain::Side::Lower, b.lower()));
                        }
                    }
                }
                return true;
            }
        }
    }

    false
}

fn gcd_bigint(a: &BigInt, b: &BigInt) -> BigInt {
    let mut x = a.abs();
    let mut y = b.abs();
    while !y.is_zero() {
        let r = &x % &y;
        x = y;
        y = r;
    }
    let _ = integer::gcd_u64(1, 1);
    x
}

fn floor_div_bigint(a: &BigInt, b: &BigInt) -> BigInt {
    let (q, r) = (a / b, a % b);
    if !r.is_zero() && (a.is_negative() ^ b.is_negative()) {
        q - 1
    } else {
        q
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use milp_core::model::{builder, column, level, row};
    use milp_core::space::node as space_node;
    use milp_core::{clock, domain};
    use milp_lp::{node as lp_node, solver as lp_solver};

    use crate::search::conflict;

    #[test]
    fn clause_store_normalizes_propagates_and_respects_level_validity() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        let obj = b.objective(vec![(x, 1), (y, 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Earlier,
        ))
        .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let l0 = level::Id::new(0);
        let l1 = level::Id::new(1);
        let at_l0 = level::View::new(l0, level::Position::Earlier).at_cutoff();

        let mut store = conflict::ConflictClauseStore::default();
        // Clause (x <= 0 OR y >= 1) valid only at level 0.
        let cid = store
            .insert_with_lbd(
                vec![
                    conflict::Literal::new(x, domain::Side::Upper, 0),
                    conflict::Literal::new(y, domain::Side::Lower, 1),
                ],
                1,
                at_l0,
                &BTreeSet::new(),
            )
            .unwrap();

        let mut trail = conflict::DomainTrail::from_problem(&problem);
        trail.tighten(
            x,
            domain::Side::Lower,
            1,
            1,
            conflict::TrailReason::Branch,
            problem.validity(),
        );

        // At level 1, the level-0 cutoff clause must NOT fire.
        let out_l1 = store.propagate(&mut trail, l1, None, 1, 100);
        assert_eq!(
            out_l1,
            conflict::ClausePropagationOutcome::Holds {
                tightened: 0,
                steps: 0
            }
        );

        // At level 0, it propagates y >= 1 via watched literals.
        let out_l0 = store.propagate(&mut trail, l0, None, 1, 100);
        assert!(matches!(
            out_l0,
            conflict::ClausePropagationOutcome::Holds { tightened: 1, .. }
        ));
        assert_eq!(trail.bounds(y), Some(domain::Bounds::new(1, 1).unwrap()));
        assert!(store.get(cid).is_some());

        store.drop_level(l1);
        assert_eq!(store.clause_count(), 0);
    }

    #[test]
    fn objective_cutoff_propagation_tightens_integer_bounds() {
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let obj = b.objective(vec![(x, 3), (y, 2)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let mut trail = conflict::DomainTrail::from_problem(&problem);
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        // 3x + 2y <= 7 -> x <= 2, y <= 3.
        let out = conflict::ConflictAnalyzer::propagate_objective_cutoff(
            &problem,
            level::Id::new(0),
            7,
            0,
            &mut trail,
            &mut clk,
        );
        assert_eq!(out, conflict::TightenOutcome::Tightened);
        assert_eq!(trail.bounds(x).unwrap().upper(), 2);
        assert_eq!(trail.bounds(y).unwrap().upper(), 3);
    }

    #[test]
    fn uip_resolution_learns_clause_from_branch_and_propagation() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        // x - y <= 0 (so x >= 1 implies y >= 1) and x + y <= 1 (conflict when x >= 1, y >= 1)
        let r0 = b
            .add_row(row::Row::at_most(
                vec![(x, 1), (y, -1)],
                0,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let r1 = b
            .add_row(row::Row::at_most(
                vec![(x, 1), (y, 1)],
                1,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
        let obj = b.objective(vec![(x, -1), (y, -1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let mut trail = conflict::DomainTrail::from_problem(&problem);
        let mut store = conflict::ConflictClauseStore::default();
        trail.tighten(
            x,
            domain::Side::Lower,
            1,
            1,
            conflict::TrailReason::Branch,
            problem.validity(),
        );
        trail.tighten(
            y,
            domain::Side::Lower,
            1,
            1,
            conflict::TrailReason::Propagation { row: r0 },
            problem.validity(),
        );
        // Contradiction on row r1: x >= 1 & y >= 1 violates x + y <= 1; resolving y >= 1 via r0
        // yields unit clause x <= 0.
        let res = conflict::ConflictAnalyzer::resolve_1uip(
            &problem,
            &trail,
            conflict::ConflictSeed::Row(r1),
            1,
            level::Id::new(0),
            &mut store,
            &BTreeSet::new(),
        );
        let cid = res.learned_clause.unwrap();
        assert_eq!(store.unit_count(), 1);
        assert_eq!(
            store.units().first().map(|(id, lit, _)| (*id, *lit)),
            Some((cid, conflict::Literal::new(x, domain::Side::Upper, 0)))
        );
    }

    #[test]
    fn farkas_signs_and_unjustified_row_implication_fail_closed() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        // z has lower bound 0 and Free upper bound so its upper origin starts Steered.
        let z = b
            .add_column(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        let r_upper = b
            .add_row(row::Row::at_most(
                vec![(x, 1), (y, 1)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let _r_lower = b
            .add_row(row::Row::at_least(
                vec![(x, 2), (y, 2)],
                3,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
        let obj = b.objective(vec![(x, 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let trail = conflict::DomainTrail::from_problem(&problem);
        assert!(!trail.is_upper_exact(z));
        assert!(trail.is_lower_exact(z));

        // Bogus propagation reason: r_upper (x + y <= 1) cannot imply y >= 1.
        let mut bogus_trail = trail.clone();
        bogus_trail.tighten(
            x,
            domain::Side::Lower,
            1,
            1,
            conflict::TrailReason::Branch,
            problem.validity(),
        );
        bogus_trail.tighten(
            y,
            domain::Side::Lower,
            1,
            1,
            conflict::TrailReason::Propagation { row: r_upper },
            problem.validity(),
        );
        let mut store = conflict::ConflictClauseStore::default();
        let res = conflict::ConflictAnalyzer::resolve_1uip(
            &problem,
            &bogus_trail,
            conflict::ConflictSeed::Row(r_upper),
            1,
            level::Id::new(0),
            &mut store,
            &BTreeSet::new(),
        );
        assert!(res.learned_clause.is_some());
        // Must retain both (x <= 0) and (y <= 0) because r_upper did NOT explain y >= 1.
        assert_eq!(store.unit_count(), 0);
        assert_eq!(store.clause_count(), 1);

        // Real LP Farkas certificate on x + y <= 1 & x + y >= 3 verifies analyze_farkas signs.
        let mut nlp =
            lp_node::NodeLp::new(Arc::new(problem.clone()), lp_solver::LpOptions::default())
                .unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out = nlp
            .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        let lp_node::NodeOutcome::Infeasible { farkas } = out else {
            panic!("expected infeasible LP with Farkas certificate");
        };
        if let Some((row, _cols)) = conflict::ConflictAnalyzer::analyze_farkas(
            &farkas,
            &problem,
            level::Id::new(0),
            &space_node::Lineage::default(),
            16,
        ) {
            // Valid learned <= row cannot hold at (0,0,0) if constant contradicts, or must be
            // satisfied by every feasible point (here none). Specifically rhs must be < 0 since all
            // coeffs sum to 0 when x+y cancelled between x+y<=1 and x+y>=3!
            assert!(
                row.terms.is_empty() && row.upper < 0,
                "expected infeasible Farkas combination 0 <= {}, got {:?}",
                row.upper,
                row.terms
            );
        }
    }
}
