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

use crate::structure;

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
