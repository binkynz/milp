//! Basis-status census of active cut rows in the node LP.

use std::collections::BTreeMap;
use std::ops;

use milp_simplex::{basis, row};

use crate::cut;
use crate::lp;

/// Counts of active cut rows in a contiguous pool range at the engine's last iterate.
///
/// Tracks total active rows, basic rows, and primally degenerate basic rows sitting at their
/// upper side within tolerance. Purely diagnostic; nothing on the solve path branches on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
    rows: u64,
    basic: u64,
    tight: u64,
}

impl Census {
    const SLACK: f64 = 1e-6;

    /// Reads the census of active cut rows in `records` at `lp`'s last iterate.
    ///
    /// Returns `None` if the engine currently has no iterate. Charges and mutates nothing.
    pub fn read(lp: &lp::NodeLp, records: ops::Range<cut::PoolRef>) -> Option<Census> {
        let iterate = lp.engine().iterate()?;
        let ranges: BTreeMap<milp_simplex::row::Id, row::Range> = lp
            .formulation()
            .rows()
            .iter()
            .map(|row| (row.id(), row.range()))
            .collect();
        let read: Vec<(Option<basis::Status>, Option<f64>, row::Range)> = lp
            .records()
            .filter(|(at, _)| {
                at.pool().is_some_and(|record| records.contains(&record)) && !lp.is_deactivated(*at)
            })
            .filter_map(|(_, row): (cut::RowRef, _)| {
                let id = lp.current(row).ok()?;
                let range = *ranges.get(&id)?;

                Some((iterate.row_status(id), iterate.activity(id), range))
            })
            .collect();
        let basic: Vec<(Option<f64>, row::Range)> = read
            .iter()
            .filter(|(status, _, _)| *status == Some(basis::Status::Basic))
            .map(|(_, activity, range)| (*activity, *range))
            .collect();

        Some(Census {
            rows: read.len() as u64,
            basic: basic.len() as u64,
            tight: basic
                .iter()
                .filter(|(activity, range)| Census::at_side(*activity, *range))
                .count() as u64,
        })
    }

    /// Returns the number of active cut rows in the sampled range.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// Returns the number of sampled active cut rows that are basic at the iterate.
    pub fn basic(&self) -> u64 {
        self.basic
    }

    /// Returns the number of basic cut rows sitting at their upper side (primally degenerate).
    pub fn tight(&self) -> u64 {
        self.tight
    }

    fn at_side(activity: Option<f64>, range: row::Range) -> bool {
        let upper = match range {
            row::Range::AtMost(upper) | row::Range::Equal(upper) => upper,
            row::Range::Between(between) => between.upper(),
            row::Range::AtLeast(_) => return false,
        };

        activity.is_some_and(|activity| activity >= upper as f64 - Census::SLACK)
    }
}
