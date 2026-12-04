//! Level root state, shared-fixing progress, and root reduced-cost cache.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

use milp_core::lp::{self, change, column, formulation};
use milp_core::model::value;
use milp_core::space::{point, start};

use crate::tree::fixing;

/// State recorded at a level's root node.
///
/// Tracks the trail mark every jump undoes to, how many shared fixings are installed below that
/// mark, the root optimum's exact reduced costs (reused as incumbents improve), and the settled
/// root optimum's relaxed point and basis snapshot.
#[derive(Clone, Debug)]
pub struct Root {
    mark: lp::Mark,
    fixed: usize,
    costs: Option<fixing::ReducedCost>,
    derived: Option<value::Value>,
    point: Option<point::Relaxed>,
    basis: Option<start::Start>,
    fixpoint: Option<Fixpoint>,
}

impl Root {
    /// Creates root state anchored at `mark` with no installed fixings or cached optimum.
    pub fn new(mark: lp::Mark) -> Root {
        Root {
            mark,
            fixed: 0,
            costs: None,
            derived: None,
            point: None,
            basis: None,
            fixpoint: None,
        }
    }

    /// Trail mark every jump in this level's tree undoes to.
    pub fn mark(&self) -> lp::Mark {
        self.mark
    }

    /// Number of shared fixings already installed below [`Root::mark`].
    pub fn fixed(&self) -> usize {
        self.fixed
    }

    /// Updates the root anchor to `mark` after installing the first `fixed` shared fixings.
    pub fn moved(&mut self, mark: lp::Mark, fixed: usize) {
        self.mark = mark;
        self.fixed = fixed;
    }

    /// Stores the root optimum's exact reduced costs for subsequent incumbent-driven fixing.
    pub fn keep(&mut self, costs: fixing::ReducedCost) {
        self.costs = Some(costs);
    }

    /// Records the settled root optimum's relaxed point and optional warm-start basis.
    pub fn settled(&mut self, point: point::Relaxed, basis: Option<start::Start>) {
        self.point = Some(point);
        self.basis = basis;
    }

    /// Returns the settled root optimum's basis snapshot, if available.
    pub fn basis(&self) -> Option<&start::Start> {
        self.basis.as_ref()
    }

    /// Returns the settled root optimum's relaxed point in problem column order, if settled.
    pub fn point(&self) -> Option<&point::Relaxed> {
        self.point.as_ref()
    }

    /// Derives newly implied root reduced-cost fixings under an incumbent `value` and `cutoff`.
    ///
    /// Returns an empty list if `value` does not strictly improve on the last derived incumbent
    /// value or if no root reduced costs are cached.
    pub fn fixings(&mut self, value: value::Value, cutoff: i64) -> Vec<change::Change> {
        if self.derived.is_some_and(|derived| derived <= value) {
            return Vec::new();
        }
        self.derived = Some(value);

        self.costs
            .as_mut()
            .map(|costs| costs.fixings(cutoff))
            .unwrap_or_default()
    }

    pub(crate) fn fixpoint(&self) -> Option<Fixpoint> {
        self.fixpoint
    }

    pub(crate) fn record_fixpoint(&mut self, fixpoint: Fixpoint) {
        self.fixpoint = Some(fixpoint);
    }

    pub(crate) fn clear_fixpoint(&mut self) {
        self.fixpoint = None;
    }
}

// Trail and row-epoch stamp of a completed row-propagation fixpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fixpoint {
    epoch: formulation::RowEpoch,
    trail_entries: usize,
}

impl Fixpoint {
    pub(crate) fn at(lp: &lp::NodeLp) -> Fixpoint {
        Fixpoint {
            epoch: lp.formulation().row_epoch(),
            trail_entries: lp.trail().entries().len(),
        }
    }

    // Columns tightened on `lp`'s trail since this fixpoint, deduplicated in canonical column
    // slot order, or `None` if the formulation's row set/ranges changed or the trail was rewound
    // below this fixpoint.
    pub(crate) fn changed_columns(self, lp: &lp::NodeLp) -> Option<Vec<column::Id>> {
        if lp.formulation().row_epoch() != self.epoch {
            return None;
        }

        lp.trail()
            .entries()
            .get(self.trail_entries..)
            .map(|entries| {
                let mut columns: Vec<column::Id> = entries
                    .iter()
                    .map(|entry| entry.change().column())
                    .collect();
                if columns.len() > 1 {
                    columns.sort_unstable_by_key(|column| column.slot());
                    columns.dedup();
                }

                columns
            })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::lp::{self, change, formulation, trail};
    use milp_core::model::{builder, column as core_column, level, row as core_row};
    use milp_simplex::{bound, column as engine_column, row as engine_row};

    use crate::tree::root;

    #[test]
    fn changed_columns_deduplicates_repeated_column_tightenings_in_slot_order() {
        let mut built = builder::Builder::new();
        let c0 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let c1 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(c0, 1), (c1, 1)],
                engine_row::Range::AtMost(15),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
        let obj = built.objective(vec![(c0, 1)]).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

        let form = formulation::Formulation::new(Arc::new(built.build())).unwrap();
        let mut node_lp = lp::NodeLp::new(form);
        let lp_c0 = node_lp.formulation().column(c0).unwrap();
        let lp_c1 = node_lp.formulation().column(c1).unwrap();
        let fixpoint = root::Fixpoint::at(&node_lp);

        assert_eq!(
            node_lp.tighten(
                &[
                    change::Change::new(lp_c1, bound::Side::Lower, 1),
                    change::Change::new(lp_c1, bound::Side::Upper, 9),
                    change::Change::new(lp_c0, bound::Side::Lower, 2),
                    change::Change::new(lp_c1, bound::Side::Lower, 3),
                ],
                trail::Reason::Branch,
                1,
            ),
            Ok(lp::Arrival::Ready)
        );

        assert_eq!(fixpoint.changed_columns(&node_lp), Some(vec![lp_c0, lp_c1]));
    }
}
