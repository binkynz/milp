//! Binary literal cliques, binary-to-bound implications, and probing deduction tables tagged
//! with [`validity::Validity`].
//!
//! # References
//!
//! - Alper Atamtürk, George L. Nemhauser, Martin W. P. Savelsbergh (2000). Conflict graphs in
//!   solving integer programming problems. European Journal of Operational Research 121(1):40-55.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::model::{column as model_col, level as model_level, row as model_row};
use milp_core::space::{node as space_node, validity};

use crate::structure;

/// Polarity of a binary literal (`x == 1` vs `x == 0`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LiteralPolarity {
    /// Positive literal (`x = 1`).
    Positive,
    /// Complemented literal (`1 - x = 1`, i.e. `x = 0`).
    Negative,
}

/// Binary variable literal `(column, polarity)`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BinaryLiteral {
    /// Binary column identifier.
    pub column: model_col::Id,
    /// Literal polarity.
    pub polarity: LiteralPolarity,
}

impl BinaryLiteral {
    /// Constructs a binary literal `(column, polarity)`.
    #[must_use]
    pub const fn new(column: model_col::Id, polarity: LiteralPolarity) -> Self {
        Self { column, polarity }
    }
}

/// Cardinality sense of a binary literal clique.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CliqueSense {
    /// At most one literal in the clique can take value `1`.
    AtMostOne,
    /// Exactly one literal in the clique must take value `1`.
    ExactlyOne,
}

/// A single binary literal clique tagged with its supporting row and [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliqueRecord {
    /// Member binary literals in canonical order.
    pub members: Vec<BinaryLiteral>,
    /// Cardinality sense (`AtMostOne` or `ExactlyOne`).
    pub sense: CliqueSense,
    /// Optional originating problem row.
    pub support_row: Option<model_row::Id>,
    /// Level and tree scope over which this clique holds.
    pub validity: validity::Validity,
}

impl CliqueRecord {
    /// Creates a clique record.
    #[must_use]
    pub fn new(
        members: Vec<BinaryLiteral>,
        sense: CliqueSense,
        support_row: Option<model_row::Id>,
        validity: validity::Validity,
    ) -> Self {
        Self {
            members,
            sense,
            support_row,
            validity,
        }
    }
}

/// Global store of binary literal cliques indexed by member column and [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CliqueTable {
    records: Vec<CliqueRecord>,
    by_column: BTreeMap<model_col::Id, Vec<usize>>,
}

impl CliqueTable {
    /// Creates an empty [`CliqueTable`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts `record` and indexes all member columns deterministically.
    pub fn insert(&mut self, record: CliqueRecord) -> usize {
        let idx = self.records.len();
        for member in &record.members {
            let list = self.by_column.entry(member.column).or_default();
            if list.last().copied() != Some(idx) {
                list.push(idx);
            }
        }
        self.records.push(record);

        idx
    }

    /// Returns all stored clique records in insertion order.
    #[must_use]
    pub fn records(&self) -> &[CliqueRecord] {
        &self.records
    }

    /// Returns indices of cliques referencing `column`.
    #[must_use]
    pub fn indices_for_column(&self, column: model_col::Id) -> &[usize] {
        self.by_column.get(&column).map_or(&[], Vec::as_slice)
    }

    /// Returns a filtered [`CliqueTable`] retaining only cliques valid globally at `level`.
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

    /// Retains in place only cliques valid at `level` and optional `lineage`.
    pub fn retain_valid(&mut self, level: model_level::Id, lineage: Option<&space_node::Lineage>) {
        self.retain_with(|v| structure::is_valid_at(v, level, lineage));
    }

    /// Retains in place only cliques whose [`validity::Validity`] satisfies `pred`.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        let kept: Vec<CliqueRecord> = self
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

/// A consequent bound change implied by fixing a binary antecedent variable.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BoundImplication {
    /// Target column tightened by the implication.
    pub column: model_col::Id,
    /// Bound side tightened (`Lower` or `Upper`).
    pub side: domain::Side,
    /// Implied bound value.
    pub value: i64,
}

impl BoundImplication {
    /// Constructs a bound implication `(column, side, value)`.
    #[must_use]
    pub const fn new(column: model_col::Id, side: domain::Side, value: i64) -> Self {
        Self {
            column,
            side,
            value,
        }
    }
}

/// Binary-to-bound implication record tagged with [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImplicationRecord {
    /// Binary antecedent column triggering the implication.
    pub antecedent: model_col::Id,
    /// Bound implied when `antecedent == 0`, if any.
    pub when_zero: Option<BoundImplication>,
    /// Bound implied when `antecedent == 1`, if any.
    pub when_one: Option<BoundImplication>,
    /// Optional supporting problem row.
    pub support_row: Option<model_row::Id>,
    /// Level and tree validity scope.
    pub validity: validity::Validity,
}

impl ImplicationRecord {
    /// Creates an implication record.
    #[must_use]
    pub const fn new(
        antecedent: model_col::Id,
        when_zero: Option<BoundImplication>,
        when_one: Option<BoundImplication>,
        support_row: Option<model_row::Id>,
        validity: validity::Validity,
    ) -> Self {
        Self {
            antecedent,
            when_zero,
            when_one,
            support_row,
            validity,
        }
    }
}

/// Directed implication graph mapping binary antecedents to bound consequences.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImplicationGraph {
    records: Vec<ImplicationRecord>,
    by_antecedent: BTreeMap<model_col::Id, Vec<usize>>,
}

impl ImplicationGraph {
    /// Creates an empty [`ImplicationGraph`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts an implication record and indexes it by antecedent column.
    pub fn insert(&mut self, record: ImplicationRecord) -> usize {
        let idx = self.records.len();
        self.by_antecedent
            .entry(record.antecedent)
            .or_default()
            .push(idx);
        self.records.push(record);

        idx
    }

    /// Returns all stored implication records.
    #[must_use]
    pub fn records(&self) -> &[ImplicationRecord] {
        &self.records
    }

    /// Iterates over implications triggered by `antecedent`.
    pub fn for_antecedent(
        &self,
        antecedent: model_col::Id,
    ) -> impl Iterator<Item = &ImplicationRecord> + '_ {
        self.by_antecedent
            .get(&antecedent)
            .into_iter()
            .flat_map(|idxs| idxs.iter().filter_map(|&i| self.records.get(i)))
    }

    /// Returns a filtered [`ImplicationGraph`] containing only records valid globally at `level`.
    #[must_use]
    pub fn filter_for_level(&self, level: model_level::Id) -> Self {
        let mut out = Self::new();
        for &rec in &self.records {
            if structure::is_valid_at(rec.validity, level, None) {
                out.insert(rec);
            }
        }

        out
    }

    /// Retains in place only implications valid at `level` and optional `lineage`.
    pub fn retain_valid(&mut self, level: model_level::Id, lineage: Option<&space_node::Lineage>) {
        self.retain_with(|v| structure::is_valid_at(v, level, lineage));
    }

    /// Retains in place only implications whose [`validity::Validity`] satisfies `pred`.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        let kept: Vec<ImplicationRecord> = self
            .records
            .iter()
            .copied()
            .filter(|rec| pred(rec.validity))
            .collect();
        *self = Self::new();
        for rec in kept {
            self.insert(rec);
        }
    }
}

/// Outcome of probing one binary branch (`binary == 0` or `binary == 1`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProbingBranchOutcome {
    /// Branch remained feasible and produced implied bound tightenings.
    Tightened,
    /// Branch proved infeasible by domain propagation.
    InfeasibleBranch,
}

/// Binary probing result record tagged with [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbingDeduction {
    /// Probed binary column.
    pub binary: model_col::Id,
    /// Fixed binary branch value (`0` or `1`).
    pub fixed_value: i64,
    /// Branch outcome (`Tightened` or `InfeasibleBranch`).
    pub outcome: ProbingBranchOutcome,
    /// Implied bound tightenings discovered on this branch.
    pub implied: Vec<BoundImplication>,
    /// Level and tree validity scope.
    pub validity: validity::Validity,
}

impl ProbingDeduction {
    /// Creates a probing deduction record.
    #[must_use]
    pub fn new(
        binary: model_col::Id,
        fixed_value: i64,
        outcome: ProbingBranchOutcome,
        implied: Vec<BoundImplication>,
        validity: validity::Validity,
    ) -> Self {
        Self {
            binary,
            fixed_value,
            outcome,
            implied,
            validity,
        }
    }
}

/// Store of binary probing deductions tagged with [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProbingResults {
    records: Vec<ProbingDeduction>,
}

impl ProbingResults {
    /// Creates an empty [`ProbingResults`] store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a probing deduction record.
    pub fn insert(&mut self, record: ProbingDeduction) {
        self.records.push(record);
    }

    /// Returns all probing deduction records.
    #[must_use]
    pub fn records(&self) -> &[ProbingDeduction] {
        &self.records
    }

    /// Returns a filtered [`ProbingResults`] retaining only records valid globally at `level`.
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

    /// Retains in place only probing deductions valid at `level` and optional `lineage`.
    pub fn retain_valid(&mut self, level: model_level::Id, lineage: Option<&space_node::Lineage>) {
        self.retain_with(|v| structure::is_valid_at(v, level, lineage));
    }

    /// Retains in place only probing deductions whose [`validity::Validity`] satisfies `pred`.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        self.records.retain(|rec| pred(rec.validity));
    }
}
