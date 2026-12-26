//! Cliques a replayed clique pass may use to justify coefficient tightening.

use milp_core::clock;

use super::super::{clique, record, working};

/// Clique table of the running clique pass.
///
/// The pass extracts one table, may retire subsumed rows, and then tightens coefficients of a
/// single row. Its steps share the table from before the first one.
pub(super) enum PassCliques {
    /// No clique may justify a coefficient.
    Outside,
    /// The pass has only retired rows.
    Opened,
    /// The pass is tightening `row`.
    Tightening {
        row: record::RowRef,
        cliques: Option<clique::coeff::IndexedCliques>,
    },
}

impl PassCliques {
    /// Advances to `rec`, which is about to be replayed on `ws`.
    pub(super) fn advance(
        self,
        rec: &record::Record,
        ws: &working::Working,
        clock: &mut clock::DetClock,
    ) -> Self {
        if matches!(rec, record::Record::CliquePassStarted) {
            return Self::Opened;
        }
        match (self, tightened_row(rec)) {
            (Self::Opened, None) if is_removal(rec) => Self::Opened,
            (Self::Opened, Some(row)) => Self::Tightening {
                row,
                cliques: clique::coeff::IndexedCliques::extract(ws, clock),
            },
            (Self::Tightening { row, cliques }, Some(next)) if row == next => {
                Self::Tightening { row, cliques }
            }
            _ => Self::Outside,
        }
    }

    pub(super) const fn cliques(&self) -> Option<&clique::coeff::IndexedCliques> {
        match self {
            Self::Tightening { cliques, .. } => cliques.as_ref(),
            Self::Outside | Self::Opened => None,
        }
    }
}

const fn tightened_row(rec: &record::Record) -> Option<record::RowRef> {
    match rec {
        record::Record::CoefficientTightened { row, .. } => Some(record::RowRef::Original(*row)),
        record::Record::SyntheticRowChanged {
            synthetic_row,
            change: record::SyntheticRowChange::CoefficientTightened { .. },
        } => Some(record::RowRef::Synthetic(*synthetic_row)),
        _ => None,
    }
}

const fn is_removal(rec: &record::Record) -> bool {
    matches!(
        rec,
        record::Record::RowRemoved { .. }
            | record::Record::SyntheticRowChanged {
                change: record::SyntheticRowChange::Removed,
                ..
            }
    )
}
