//! Directed binary-to-bound implication and variable upper bound tables.

use std::collections::BTreeMap;

use milp_core::problem::{column, constraint};
use milp_core::space::validity;

use crate::kernel::trail;

/// Directed binary-to-bound implication (`trigger => implied`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImplicationEdge {
    /// Condition literal that must hold.
    pub trigger: trail::Literal,
    /// Implied bound literal triggered whenever `trigger` holds.
    pub implied: trail::Literal,
    /// Originating constraint, if any.
    pub support: Option<constraint::Id>,
    /// Level and subtree validity scope.
    pub validity: validity::Validity,
}

/// Binary-to-bound implication graph indexed by trigger column.
///
/// The trigger column side is a dense table indexed by column slot and grown on demand, so
/// [`ImplicationTable::edges_of`] is a constant-time lookup. The index is a pure function of
/// the stored edges, so equality compares edges only and ignores the edit revision.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct ImplicationTable {
    edges: Vec<ImplicationEdge>,
    by_trigger_col: Vec<Vec<usize>>,
    revision: u64,
}

impl PartialEq for ImplicationTable {
    fn eq(&self, other: &Self) -> bool {
        self.edges == other.edges
    }
}

impl Eq for ImplicationTable {}

impl ImplicationTable {
    /// Creates an empty [`ImplicationTable`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an implication edge.
    pub fn insert(&mut self, edge: ImplicationEdge) -> usize {
        let idx = self.edges.len();
        super::push_column_index(&mut self.by_trigger_col, edge.trigger.column, idx);
        self.edges.push(edge);
        self.revision = self.revision.wrapping_add(1);

        idx
    }

    /// Edit revision of this table, changed by every mutating call.
    ///
    /// Equal revisions imply equal edges only when both were read from the same table: a new
    /// table starts again at zero and a clone continues from its source's revision.
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// All stored implication edges.
    #[must_use]
    pub fn edges(&self) -> &[ImplicationEdge] {
        &self.edges
    }

    /// Implication edge indices triggered by tightening `col`.
    #[must_use]
    pub fn edges_of(&self, col: column::Id) -> &[usize] {
        self.by_trigger_col
            .get(col.slot())
            .map_or(&[], Vec::as_slice)
    }

    /// Retains edges matching `pred` and rebuilds index lists.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        self.revision = self.revision.wrapping_add(1);
        self.edges.retain(|edge| pred(edge.validity));
        self.by_trigger_col.clear();
        for (idx, edge) in self.edges.iter().enumerate() {
            super::push_column_index(&mut self.by_trigger_col, edge.trigger.column, idx);
        }
    }
}

/// Variable upper bound entry `variable <= factor * binary + offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VubEntry {
    /// Target column.
    pub variable: column::Id,
    /// Controlling binary column.
    pub binary: column::Id,
    /// Exact capacity multiplier.
    pub factor: i128,
    /// Constant base offset when `binary == 0`.
    pub offset: i128,
    /// Level and tree validity scope.
    pub validity: validity::Validity,
}

impl VubEntry {
    /// Constructs a [`VubEntry`] directly from its fields.
    #[must_use]
    pub const fn new(
        variable: column::Id,
        binary: column::Id,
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

/// Table of variable upper bounds indexed by variable column.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VubTable {
    by_variable: BTreeMap<column::Id, Vec<VubEntry>>,
}

impl VubTable {
    /// Creates an empty [`VubTable`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a [`VubEntry`].
    pub fn insert(&mut self, entry: VubEntry) {
        self.by_variable
            .entry(entry.variable)
            .or_default()
            .push(entry);
    }

    /// VUB entries bounding `variable`.
    #[must_use]
    pub fn entries_of(&self, variable: column::Id) -> &[VubEntry] {
        self.by_variable.get(&variable).map_or(&[], Vec::as_slice)
    }

    /// Retains entries matching `pred`.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        for list in self.by_variable.values_mut() {
            list.retain(|entry| pred(entry.validity));
        }
        self.by_variable.retain(|_, list| !list.is_empty());
    }
}
