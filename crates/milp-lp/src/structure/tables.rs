//! Variable upper bounds (`VubMap`), row-side structural classifications (`RowClasses`), and
//! column constraint lock counts (`Locks`), all tagged with [`validity::Validity`].
//!
//! # References
//!
//! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve
//!   MIPs. Operations Research 49(3):363-371.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::model::{column as model_col, level as model_level, problem, row as model_row};
use milp_core::space::{node as space_node, validity};

use crate::structure::{self, graph};

/// Variable upper bound `variable <= factor * binary + offset` tagged with [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VubEntry {
    /// Bounded flow/continuous/integer variable.
    pub variable: model_col::Id,
    /// Controlling binary variable.
    pub binary: model_col::Id,
    /// Positive capacity multiplier on `binary`.
    pub factor: i128,
    /// Constant offset when `binary == 0`.
    pub offset: i128,
    /// Level and tree validity scope.
    pub validity: validity::Validity,
}

impl VubEntry {
    /// Constructs a [`VubEntry`].
    #[must_use]
    pub const fn new(
        variable: model_col::Id,
        binary: model_col::Id,
        factor: i128,
        offset: i128,
        validity: validity::Validity,
    ) -> Self {
        Self {
            variable,
            binary,
            factor,
            offset,
            validity,
        }
    }
}

/// Table of variable upper bounds indexed by bounded variable and [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VubMap {
    entries: BTreeMap<model_col::Id, Vec<VubEntry>>,
}

impl VubMap {
    /// Creates an empty [`VubMap`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a variable upper bound entry.
    pub fn insert(&mut self, entry: VubEntry) {
        self.entries.entry(entry.variable).or_default().push(entry);
    }

    /// Returns all VUB entries registered for `variable`.
    #[must_use]
    pub fn entries_of(&self, variable: model_col::Id) -> &[VubEntry] {
        self.entries.get(&variable).map_or(&[], Vec::as_slice)
    }

    /// Returns the first VUB entry for `variable` valid at `level` and optional `lineage`.
    #[must_use]
    pub fn of(
        &self,
        variable: model_col::Id,
        level: model_level::Id,
        lineage: Option<&space_node::Lineage>,
    ) -> Option<&VubEntry> {
        self.entries
            .get(&variable)?
            .iter()
            .find(|e| structure::is_valid_at(e.validity, level, lineage))
    }

    /// Iterates over all stored [`VubEntry`] items in canonical column order.
    pub fn iter(&self) -> impl Iterator<Item = &VubEntry> + '_ {
        self.entries.values().flat_map(|list| list.iter())
    }

    /// Returns a filtered [`VubMap`] retaining only entries valid globally at `level`.
    #[must_use]
    pub fn filter_for_level(&self, level: model_level::Id) -> Self {
        let mut out = Self::new();
        for entry in self.iter() {
            if structure::is_valid_at(entry.validity, level, None) {
                out.insert(*entry);
            }
        }

        out
    }

    /// Retains in place only entries valid at `level` and optional `lineage`.
    pub fn retain_valid(&mut self, level: model_level::Id, lineage: Option<&space_node::Lineage>) {
        self.retain_with(|v| structure::is_valid_at(v, level, lineage));
    }

    /// Retains in place only entries whose [`validity::Validity`] satisfies `pred`.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        for list in self.entries.values_mut() {
            list.retain(|e| pred(e.validity));
        }
        self.entries.retain(|_, list| !list.is_empty());
    }
}

/// Classification standing of one finite constraint row side.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RowStanding {
    /// Multi-column active constraint eligible for separation and structural passes.
    Candidate,
    /// Redundant over active column boxes.
    Redundant,
    /// Equivalent to a single-variable bound or constant.
    Bound,
    /// Exact `i128` normalization overflowed.
    Unrepresentable,
    /// Trivially infeasible over active column boxes.
    Infeasible,
}

/// Structural constraint pattern recognized on a normalized finite row side.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RowProperty {
    /// Every unfixed column is binary (`[0, 1]` integer).
    Binary,
    /// Unit-coefficient binary packing/covering/partitioning row.
    UnitBinary,
    /// General weighted binary knapsack row.
    Knapsack,
    /// Mixed-binary row with finitely boxed non-binary columns.
    MixedBinary,
    /// Two-column variable-bound row.
    VariableBound,
    /// Mixed-binary row carrying a known variable upper bound.
    FlowLike,
    /// Pure integer knapsack with non-binary integer columns.
    IntegerKnapsack,
    /// General linear constraint outside specialized classes.
    General,
    /// Unbounded activity on the normalized side.
    Unbounded,
}

/// Classification record for one finite side of a constraint row.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowClassRecord {
    /// Problem row identifier.
    pub row: model_row::Id,
    /// Finite side (`Lower` or `Upper`).
    pub side: domain::Side,
    /// Classification standing.
    pub standing: RowStanding,
    /// Structural properties exhibited by this side.
    pub properties: Vec<RowProperty>,
    /// Unfixed term count.
    pub length: usize,
    /// Unfixed binary term count.
    pub binaries: usize,
    /// Unfixed integer term count.
    pub integers: usize,
    /// Level and tree validity scope.
    pub validity: validity::Validity,
}

impl RowClassRecord {
    /// Creates a [`RowClassRecord`].
    #[must_use]
    pub fn new(
        row: model_row::Id,
        side: domain::Side,
        standing: RowStanding,
        properties: Vec<RowProperty>,
        (length, binaries, integers): (usize, usize, usize),
        validity: validity::Validity,
    ) -> Self {
        Self {
            row,
            side,
            standing,
            properties,
            length,
            binaries,
            integers,
            validity,
        }
    }
}

/// Store of row-side structural classifications tagged with [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RowClasses {
    records: Vec<RowClassRecord>,
}

impl RowClasses {
    /// Creates an empty [`RowClasses`] store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a row classification record.
    pub fn insert(&mut self, record: RowClassRecord) {
        self.records.push(record);
    }

    /// Returns all stored classification records.
    #[must_use]
    pub fn records(&self) -> &[RowClassRecord] {
        &self.records
    }

    /// Returns a filtered [`RowClasses`] store retaining only records valid globally at `level`.
    #[must_use]
    pub fn filter_for_level(&self, level: model_level::Id) -> Self {
        Self {
            records: self
                .records
                .iter()
                .filter(|rec| structure::is_valid_at(rec.validity, level, None))
                .cloned()
                .collect(),
        }
    }

    /// Retains in place only records valid at `level` and optional `lineage`.
    pub fn retain_valid(&mut self, level: model_level::Id, lineage: Option<&space_node::Lineage>) {
        self.retain_with(|v| structure::is_valid_at(v, level, lineage));
    }

    /// Retains in place only records whose [`validity::Validity`] satisfies `pred`.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        self.records.retain(|rec| pred(rec.validity));
    }
}

/// Down-lock and up-lock counts for a single variable.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LockCounts {
    /// Number of constraint sides blocking decreases of the variable.
    pub down: u32,
    /// Number of constraint sides blocking increases of the variable.
    pub up: u32,
}

impl LockCounts {
    /// Creates a [`LockCounts`] pair `(down, up)`.
    #[must_use]
    pub const fn new(down: u32, up: u32) -> Self {
        Self { down, up }
    }
}

/// Lock-count entry for a column tagged with [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LockEntry {
    /// Target column identifier.
    pub column: model_col::Id,
    /// Down-lock and up-lock counts.
    pub counts: LockCounts,
    /// Level and tree validity scope.
    pub validity: validity::Validity,
}

impl LockEntry {
    /// Creates a [`LockEntry`].
    #[must_use]
    pub const fn new(
        column: model_col::Id,
        counts: LockCounts,
        validity: validity::Validity,
    ) -> Self {
        Self {
            column,
            counts,
            validity,
        }
    }
}

/// Store of variable lock counts tagged with [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Locks {
    entries: BTreeMap<model_col::Id, Vec<LockEntry>>,
}

impl Locks {
    /// Creates an empty [`Locks`] store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Computes global all-levels lock counts over every row of `problem`.
    #[must_use]
    pub fn from_problem(problem: &problem::MipProblem) -> Self {
        let mut counts = vec![LockCounts::default(); problem.columns().len()];
        for (_, row) in problem.rows().iter() {
            let (lo, hi) = row.bounds();
            let has_lo = lo.is_some();
            let has_hi = hi.is_some();
            for &(col, coeff) in row.terms() {
                let Some(entry) = counts.get_mut(col.slot()) else {
                    continue;
                };
                if coeff > 0 {
                    if has_lo {
                        entry.down = entry.down.saturating_add(1);
                    }
                    if has_hi {
                        entry.up = entry.up.saturating_add(1);
                    }
                } else if coeff < 0 {
                    if has_lo {
                        entry.up = entry.up.saturating_add(1);
                    }
                    if has_hi {
                        entry.down = entry.down.saturating_add(1);
                    }
                }
            }
        }

        let validity = problem.validity();
        let mut out = Self::new();
        for ((id, _), c) in problem.columns().iter().zip(counts) {
            out.insert(LockEntry {
                column: id,
                counts: c,
                validity,
            });
        }

        out
    }

    /// Inserts a lock entry for a column.
    pub fn insert(&mut self, entry: LockEntry) {
        self.entries.entry(entry.column).or_default().push(entry);
    }

    /// Aggregates valid lock counts for `column` at `level` and optional `lineage`.
    #[must_use]
    pub fn counts(
        &self,
        column: model_col::Id,
        level: model_level::Id,
        lineage: Option<&space_node::Lineage>,
    ) -> LockCounts {
        let Some(list) = self.entries.get(&column) else {
            return LockCounts::default();
        };

        list.iter()
            .filter(|e| structure::is_valid_at(e.validity, level, lineage))
            .fold(LockCounts::default(), |acc, e| LockCounts {
                down: acc.down.saturating_add(e.counts.down),
                up: acc.up.saturating_add(e.counts.up),
            })
    }

    /// Returns a filtered [`Locks`] store retaining only entries valid globally at `level`.
    #[must_use]
    pub fn filter_for_level(&self, level: model_level::Id) -> Self {
        let mut out = Self::new();
        for list in self.entries.values() {
            for &entry in list {
                if structure::is_valid_at(entry.validity, level, None) {
                    out.insert(entry);
                }
            }
        }

        out
    }

    /// Retains in place only lock entries valid at `level` and optional `lineage`.
    pub fn retain_valid(&mut self, level: model_level::Id, lineage: Option<&space_node::Lineage>) {
        self.retain_with(|v| structure::is_valid_at(v, level, lineage));
    }

    /// Retains in place only lock entries whose [`validity::Validity`] satisfies `pred`.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        for list in self.entries.values_mut() {
            list.retain(|e| pred(e.validity));
        }
        self.entries.retain(|_, list| !list.is_empty());
    }
}

/// One binary literal term in a generalized upper bound link: `weight * literal`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GubTerm {
    /// Binary variable literal belonging to the governing clique.
    pub literal: graph::BinaryLiteral,
    /// Single-choice contribution added when `literal == 1`.
    pub weight: i128,
}

impl GubTerm {
    /// Creates a [`GubTerm`] pairing `literal` with single-choice `weight`.
    #[must_use]
    pub const fn new(literal: graph::BinaryLiteral, weight: i128) -> Self {
        Self { literal, weight }
    }
}

/// Linear constraint pairing a single target column with a single-choice binary clique:
/// `target_coeff * target - sum(weight_j * literal_j) in [lower, upper]`.
///
/// Any clique member omitted from the originating linear row appears in [`GubLink::terms`] with
/// `weight = 0` so `ExactlyOne` vs `AtMostOne` zero-choice semantics remain exact under fixings.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GubLink {
    /// Originating linear constraint row identifier.
    pub row: model_row::Id,
    /// Optional supporting clique row identifier enforcing the GUB constraint.
    pub clique_row: Option<model_row::Id>,
    /// Target column paired with the clique.
    pub target: model_col::Id,
    /// Non-zero exact coefficient on `target`.
    pub target_coeff: i128,
    /// Optional exact adjusted lower bound after complementing negative literals.
    pub lower: Option<i128>,
    /// Optional exact adjusted upper bound after complementing negative literals.
    pub upper: Option<i128>,
    /// Governing clique cardinality (`AtMostOne` or `ExactlyOne`).
    pub clique_sense: graph::CliqueSense,
    /// All governing clique literals paired with single-choice weights in canonical order.
    pub terms: Vec<GubTerm>,
    /// Level and subtree validity scope.
    pub validity: validity::Validity,
}

impl GubLink {
    /// Creates a [`GubLink`] record from `(row, clique_row)`, `(target, target_coeff)`,
    /// `(lower, upper)`, `clique_sense`, `terms`, and `validity`.
    #[must_use]
    pub fn new(
        rows: (model_row::Id, Option<model_row::Id>),
        target: (model_col::Id, i128),
        bounds: (Option<i128>, Option<i128>),
        clique_sense: graph::CliqueSense,
        terms: Vec<GubTerm>,
        validity: validity::Validity,
    ) -> Self {
        Self {
            row: rows.0,
            clique_row: rows.1,
            target: target.0,
            target_coeff: target.1,
            lower: bounds.0,
            upper: bounds.1,
            clique_sense,
            terms,
            validity,
        }
    }
}

/// Store of generalized upper bound links indexed by target and member columns and scoped by
/// [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GubLinks {
    records: Vec<GubLink>,
    by_column: BTreeMap<model_col::Id, Vec<usize>>,
}

impl GubLinks {
    /// Creates an empty [`GubLinks`] store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts `link` and indexes its target and member columns deterministically.
    pub fn insert(&mut self, link: GubLink) -> usize {
        let idx = self.records.len();
        let mut cols = Vec::with_capacity(link.terms.len().saturating_add(1));
        cols.push(link.target);
        for term in &link.terms {
            cols.push(term.literal.column);
        }
        cols.sort_unstable();
        cols.dedup();
        for col in cols {
            self.by_column.entry(col).or_default().push(idx);
        }
        self.records.push(link);

        idx
    }

    /// Returns all stored [`GubLink`] records in insertion order.
    #[must_use]
    pub fn records(&self) -> &[GubLink] {
        &self.records
    }

    /// Returns indices into [`Self::records`] referencing `column` (as target or clique member).
    #[must_use]
    pub fn indices_for_column(&self, column: model_col::Id) -> &[usize] {
        self.by_column.get(&column).map_or(&[], Vec::as_slice)
    }

    /// Returns a filtered [`GubLinks`] store retaining only links valid globally at `level`.
    #[must_use]
    pub fn filter_for_level(&self, level: model_level::Id) -> Self {
        let mut out = Self::new();
        for rec in &self.records {
            if structure::is_valid_at(rec.validity, level, None) {
                out.insert(rec.clone());
            }
        }

        out
    }

    /// Retains in place only links valid at `level` and optional `lineage`.
    pub fn retain_valid(&mut self, level: model_level::Id, lineage: Option<&space_node::Lineage>) {
        self.retain_with(|v| structure::is_valid_at(v, level, lineage));
    }

    /// Retains in place only links whose [`validity::Validity`] satisfies `pred`.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        let kept: Vec<GubLink> = self
            .records
            .iter()
            .filter(|rec| pred(rec.validity))
            .cloned()
            .collect();
        *self = Self::new();
        for rec in kept {
            self.insert(rec);
        }
    }
}
