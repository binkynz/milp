//! Keep every column and row a later hold, the tie order, an indicator record, or a lazy family reads, because removing them would break caller semantics.

use crate::model::{problem, row};
use crate::space::hold;

// What presolve may narrow but its primal passes never remove: the columns with a tie entry (which
// the column passes alone may fix or merge, reading the entries), both columns of every
// indicator record, every column a lazy family reads or owns and every column a level's lowering
// names in its support; the level rows and
// every row a lowering names. A lowering names what it caps beyond what the rows and the level's
// costs give; one that reads its caps from those names nothing, and a column it caps may be removed
// (see `postsolve::Fate`). A protected column at one value stays as a column with that box. The row
// of every indicator record is set aside: kept, and read by no pass. The search enforces the rule
// from the record's columns and from the row wherever a point breaks it, and builds its LP without
// the row, so a reduction read from the row would make the reduced problem's other rows and boxes
// differ from what they are without it, and with them the LP the search starts from. Leaving a row
// unread only leaves reductions unmade. A row a level or a hold also names stays kept and read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Protected {
    columns: Vec<guard::Guard>,
    rows: Vec<guard::Guard>,
}

impl Protected {
    pub(crate) fn of(
        problem: &problem::MipProblem,
        lowering: &impl hold::HoldLowering,
    ) -> Protected {
        let mut columns = vec![guard::Guard::Open; problem.columns().len()];
        let mut rows: Vec<guard::Guard> = problem
            .rows()
            .iter()
            .map(|(_, row)| match row.origin() {
                row::Origin::Level(_) => guard::Guard::Kept,
                row::Origin::Model(_) => guard::Guard::Open,
            })
            .collect();
        // Set before the columns kept below, so a column both ranked and kept stays kept.
        for entry in problem.tie().entries() {
            if let Some(guard) = columns.get_mut(entry.column().slot()) {
                *guard = guard::Guard::Ranked;
            }
        }
        let mut keep_column = |slot: usize| {
            if let Some(guard) = columns.get_mut(slot) {
                *guard = guard::Guard::Kept;
            }
        };
        for record in problem.indicators().records() {
            keep_column(record.literal().slot());
            keep_column(record.forced().slot());
            if let Some(guard) = rows.get_mut(record.row().slot())
                && *guard == guard::Guard::Open
            {
                *guard = guard::Guard::Aside;
            }
        }
        // A lazy family's columns keep their ids, so its rows and points mean the same in both
        // problems, and no dual pass reads them, since the family's rows are not among the rows.
        for family in problem.families().iter() {
            for column in family.support().iter().chain(family.owned()) {
                keep_column(column.slot());
            }
        }
        for (level, listed) in problem.objectives().levels() {
            let (named, lowered) = lowering.support(level);
            for column in named {
                keep_column(column.slot());
            }
            for row in lowered.into_iter().chain(listed.row()) {
                if let Some(guard) = rows.get_mut(row.slot())
                    && *guard == guard::Guard::Open
                {
                    *guard = guard::Guard::Kept;
                }
            }
        }

        Protected { columns, rows }
    }

    pub(crate) fn column(&self, slot: usize) -> guard::Guard {
        self.columns
            .get(slot)
            .copied()
            .unwrap_or(guard::Guard::Kept)
    }

    pub(crate) fn row(&self, slot: usize) -> guard::Guard {
        self.rows.get(slot).copied().unwrap_or(guard::Guard::Kept)
    }
}

pub(crate) mod guard {
    // Open: presolve may remove it. Kept: it stays, its bounds and sides still narrowed and its
    // fixed columns still folded into its range. Aside, a row only: it stays and its fixed columns
    // still fold, but no pass reads it, so nothing is derived from it and it counts towards no
    // share or cap. Ranked, a column only: a tie entry names it and nothing else protects it; every
    // primal pass reads it as Kept, and only the column passes, which read the tie order, may fix or
    // merge it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Guard {
        Open,
        Kept,
        Aside,
        Ranked,
    }
}
