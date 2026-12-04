//! Node LP column and integrality table.

use crate::lp::column;
use crate::model::column as core_column;
use crate::model::{ids, problem};

/// The node LP's columns in canonical slot order, paired with their integrality.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Map {
    columns: Vec<(column::Id, core_column::Integrality)>,
}

impl Map {
    /// Builds a column map from `problem` and its engine identifier mapping `ids`.
    ///
    /// Returns `None` if any problem column is missing from `ids`.
    pub fn new(problem: &problem::MipProblem, ids: &ids::EngineIds) -> Option<Map> {
        let columns = problem
            .columns()
            .iter()
            .map(|(id, listed)| Some((column::Id::new(ids.column(id)?), listed.integrality())))
            .collect::<Option<Vec<_>>>()?;

        Some(Map { columns })
    }

    /// Returns the node LP column at the slot of problem column `id`.
    pub fn column(&self, id: crate::model::column::Id) -> Option<column::Id> {
        self.columns.get(id.slot()).map(|(listed, _)| *listed)
    }

    /// Returns the integrality requirement of node LP column `id`.
    pub fn integrality(&self, id: column::Id) -> Option<core_column::Integrality> {
        self.columns
            .get(id.slot())
            .map(|(_, integrality)| *integrality)
    }

    /// Returns the number of columns in the map.
    pub fn count(&self) -> usize {
        self.columns.len()
    }

    /// Iterates over all `(column, integrality)` entries in canonical slot order.
    pub fn columns(&self) -> impl Iterator<Item = (column::Id, core_column::Integrality)> + '_ {
        self.columns.iter().copied()
    }
}
