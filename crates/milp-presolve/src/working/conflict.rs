//! Shared contradiction lookup helper for presolve bound-update sites.

use milp_core::problem;

use super as working;
use crate::record;

impl working::Working {
    /// Returns the first recorded contradiction, or falls back to a column contradiction
    /// attributed to `(column, row)`.
    #[must_use]
    pub(crate) fn take_conflict(
        &self,
        column: problem::column::Id,
        row: Option<problem::constraint::Id>,
    ) -> record::Contradiction {
        debug_assert!(
            self.log.contradiction.is_some(),
            "infeasible bound update without a recorded contradiction"
        );
        self.log
            .contradiction
            .clone()
            .unwrap_or(record::Contradiction::Column { column, row })
    }
}
