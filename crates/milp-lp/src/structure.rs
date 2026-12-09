//! Unified level- and tree-scoped structural store ([`Structure`]).
//!
//! Collects cliques, implication graphs, variable upper bounds, row classifications, column lock
//! counts, and binary probing deductions under [`validity::Validity`] tags (`AllLevels`, `Level`,
//! `After`, `Below(NodeId)`). Zero interior mutability (`Send + Sync`), with
//! [`Structure::filter_for_level`] and [`is_valid_at`] preventing stale held-level facts from
//! leaking across lexicographic objective transitions.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

pub mod graph;
pub mod tables;

use milp_core::model::level as model_level;
use milp_core::space::{node as space_node, validity};

/// Unified global structural analysis store (`Send + Sync`, zero interior mutability) scoped by
/// [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Structure {
    /// Binary literal cliques.
    pub cliques: graph::CliqueTable,
    /// Binary-to-bound implication graph.
    pub implications: graph::ImplicationGraph,
    /// Variable upper bound (`x <= factor * y + offset`) map.
    pub vubs: tables::VubMap,
    /// Generalized upper bound links pairing a target variable with a binary clique.
    pub gub_links: tables::GubLinks,
    /// Per-row-side structural classifications.
    pub row_classes: tables::RowClasses,
    /// Variable down/up lock counts.
    pub locks: tables::Locks,
    /// Binary probing deductions.
    pub probing: graph::ProbingResults,
}

impl Structure {
    /// Creates an empty [`Structure`] store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a cloned [`Structure`] containing only globally-scoped entries valid at `level`,
    /// cleanly dropping stale level-specific or subtree-local facts across lex transitions.
    #[must_use]
    pub fn filter_for_level(&self, level: model_level::Id) -> Self {
        Self {
            cliques: self.cliques.filter_for_level(level),
            implications: self.implications.filter_for_level(level),
            vubs: self.vubs.filter_for_level(level),
            gub_links: self.gub_links.filter_for_level(level),
            row_classes: self.row_classes.filter_for_level(level),
            locks: self.locks.filter_for_level(level),
            probing: self.probing.filter_for_level(level),
        }
    }

    /// Retains in place only entries valid at `level` and optional `lineage`.
    pub fn retain_for_level(
        &mut self,
        level: model_level::Id,
        lineage: Option<&space_node::Lineage>,
    ) {
        self.retain_with(|v| is_valid_at(v, level, lineage));
    }

    /// Returns a cloned [`Structure`] retaining only entries satisfying `pred`.
    #[must_use]
    pub fn filter_with<F>(&self, mut pred: F) -> Self
    where
        F: FnMut(validity::Validity) -> bool,
    {
        let mut out = self.clone();
        out.retain_with(&mut pred);

        out
    }

    /// Retains in place only entries whose [`validity::Validity`] satisfies `pred`.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        self.cliques.retain_with(&mut pred);
        self.implications.retain_with(&mut pred);
        self.vubs.retain_with(&mut pred);
        self.gub_links.retain_with(&mut pred);
        self.row_classes.retain_with(&mut pred);
        self.locks.retain_with(&mut pred);
        self.probing.retain_with(&mut pred);
    }
}

/// Returns `true` iff `validity` holds at lexicographic `level` and optional search-tree
/// `lineage` (`Region::Below` requires `lineage` to contain that ancestor node).
#[must_use]
pub fn is_valid_at(
    validity: validity::Validity,
    level: model_level::Id,
    lineage: Option<&space_node::Lineage>,
) -> bool {
    if !validity.reach().holds_at(level) {
        return false;
    }
    match (validity.region(), lineage) {
        (validity::Region::Global, _) => true,
        (validity::Region::Below(_), None) => false,
        (validity::Region::Below(node), Some(lin)) => lin.holds(node),
    }
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::model::{builder, column, level, row};
    use milp_core::space::{node as space_node, validity};

    use crate::structure::{self, graph, tables};

    const fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn structure_is_send_sync_and_filters_across_lex_levels() {
        assert_send_sync::<structure::Structure>();

        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        b.add_row(row::Row::at_most(
            vec![(y, 1), (x, -5)],
            0,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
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
        let global = problem.validity();
        let at_l0 = level::View::new(l0, level::Position::Earlier).at_cutoff();
        let after_l0 = level::View::new(l0, level::Position::Earlier).after();
        let nid = space_node::NodeId::new(space_node::NodeId::epoch_of(l0, 0), 1);
        let local = validity::Validity::below(nid);

        assert!(structure::is_valid_at(global, l0, None));
        assert!(structure::is_valid_at(at_l0, l0, None));
        assert!(!structure::is_valid_at(at_l0, l1, None));
        assert!(!structure::is_valid_at(after_l0, l0, None));
        assert!(structure::is_valid_at(after_l0, l1, None));
        assert!(!structure::is_valid_at(local, l0, None));

        let mut store = structure::Structure::new();
        store.locks = tables::Locks::from_problem(&problem);
        store.cliques.insert(graph::CliqueRecord::new(
            vec![graph::BinaryLiteral::new(
                x,
                graph::LiteralPolarity::Positive,
            )],
            graph::CliqueSense::AtMostOne,
            None,
            at_l0,
        ));
        store.cliques.insert(graph::CliqueRecord::new(
            vec![graph::BinaryLiteral::new(
                x,
                graph::LiteralPolarity::Positive,
            )],
            graph::CliqueSense::ExactlyOne,
            None,
            after_l0,
        ));
        store.implications.insert(graph::ImplicationRecord::new(
            x,
            Some(graph::BoundImplication::new(y, domain::Side::Upper, 0)),
            None,
            None,
            global,
        ));
        store.vubs.insert(tables::VubEntry::new(y, x, 5, 0, local));

        let at0 = store.filter_for_level(l0);
        assert_eq!(at0.cliques.records().len(), 1);
        assert_eq!(at0.implications.records().len(), 1);
        assert!(at0.vubs.of(y, l0, None).is_none());

        let at1 = store.filter_for_level(l1);
        assert_eq!(at1.cliques.records().len(), 1);
        assert_eq!(
            at1.cliques.records().first().unwrap().sense,
            graph::CliqueSense::ExactlyOne
        );
        assert_eq!(at1.locks.counts(y, l1, None), tables::LockCounts::new(0, 1));
    }
}
