//! Protection guards for columns and rows referenced by level holds, tie orders, indicators,
//! or lazy constraint families.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use milp_core::model::{column, problem, row};
use milp_core::space::hold;

/// Protection classification for each column and row during presolve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Protected {
    columns: Vec<Guard>,
    rows: Vec<Guard>,
}

/// Protection status of an individual column or row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Guard {
    /// Presolve may rewrite, tighten, or remove the item.
    Open,
    /// Presolve must keep the item (may narrow bounds and fold fixed terms, never eliminate).
    Kept,
    /// Indicator row: kept intact and excluded from primal inference passes.
    Aside,
    /// Column named only by tie-breaking entries; primal passes treat it as `Kept`, while the
    /// column stage may fix or merge it according to the tie order.
    Ranked,
}

impl Protected {
    pub(crate) fn with_kept_columns(
        problem: &problem::MipProblem,
        lowering: &impl hold::HoldLowering,
        kept_columns: &[column::Id],
    ) -> Self {
        let mut columns = vec![Guard::Open; problem.columns().len()];
        let mut rows: Vec<Guard> = problem
            .rows()
            .iter()
            .map(|(_, listed)| match listed.origin() {
                row::Origin::Level(_) => Guard::Kept,
                row::Origin::Model(_) => Guard::Open,
            })
            .collect();

        for entry in problem.tie().entries() {
            if let Some(guard) = columns.get_mut(entry.column().slot()) {
                *guard = Guard::Ranked;
            }
        }
        let mut keep_column = |slot: usize| {
            if let Some(guard) = columns.get_mut(slot) {
                *guard = Guard::Kept;
            }
        };
        for indicator in problem.indicators().records() {
            keep_column(indicator.literal().slot());
            keep_column(indicator.forced().slot());
            if let Some(guard) = rows.get_mut(indicator.row().slot())
                && *guard == Guard::Open
            {
                *guard = Guard::Aside;
            }
        }
        // Keep every column named in any lazy family's support or owned set so lazy callbacks
        // retain stable identity and column-stage dual passes never eliminate them.
        for family in problem.families().iter() {
            for col in family.support().iter().chain(family.owned()) {
                keep_column(col.slot());
            }
        }
        for (level, listed) in problem.objectives().levels() {
            let (named, lowered) = lowering.support(level);
            for col in named {
                keep_column(col.slot());
            }
            for row in lowered.into_iter().chain(listed.row()) {
                if let Some(guard) = rows.get_mut(row.slot())
                    && *guard == Guard::Open
                {
                    *guard = Guard::Kept;
                }
            }
        }
        for col in kept_columns {
            keep_column(col.slot());
        }

        Self { columns, rows }
    }

    pub(crate) fn column(&self, slot: usize) -> Guard {
        self.columns.get(slot).copied().unwrap_or(Guard::Kept)
    }

    pub(crate) fn row(&self, slot: usize) -> Guard {
        self.rows.get(slot).copied().unwrap_or(Guard::Kept)
    }
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::model::{builder, column, level, problem, row, tie};
    use milp_core::space::hold;

    use crate::protected;

    struct NoHolds;

    impl hold::HoldLowering for NoHolds {
        fn hold(
            &self,
            _level: level::Id,
            _value: i128,
        ) -> Result<hold::Effect, milp_core::invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn cap(
            &self,
            _level: level::Id,
            _value: i128,
        ) -> Result<hold::Effect, milp_core::invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
            (Vec::new(), Vec::new())
        }
    }

    #[test]
    fn kept_columns_upgrade_open_and_ranked_guards_to_kept() {
        let mut b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let x0 = b.column(unit, column::Integrality::Integer).unwrap();
        let x1 = b.column(unit, column::Integrality::Integer).unwrap();
        b.tie(tie::Entry::new(tie::Coordinate::new(0), x1, 1))
            .unwrap();
        let problem: problem::MipProblem = b.build();

        let p0 = protected::Protected::with_kept_columns(&problem, &NoHolds, &[]);
        assert_eq!(p0.column(x0.slot()), protected::Guard::Open);
        assert_eq!(p0.column(x1.slot()), protected::Guard::Ranked);

        let p1 = protected::Protected::with_kept_columns(&problem, &NoHolds, &[x0, x1]);
        assert_eq!(p1.column(x0.slot()), protected::Guard::Kept);
        assert_eq!(p1.column(x1.slot()), protected::Guard::Kept);
    }
}
