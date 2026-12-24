//! Reusable FTRAN/BTRAN work vectors and single-use spike handoff.

use crate::factor::route;
use crate::sparse::scattered;
use crate::{session, slot};

/// Reusable FTRAN/BTRAN work vectors and single-use spike handoff.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Scratch {
    rows: scattered::Scattered<slot::Row>,
    positions: scattered::Scattered<slot::Position>,
    pub(super) spike: Vec<(slot::Row, f64)>,
    held: Held,
}

impl Scratch {
    pub(super) fn new(rows: u32) -> Scratch {
        Scratch {
            rows: scattered::Scattered::new(rows),
            positions: scattered::Scattered::new(rows),
            spike: Vec::new(),
            held: Held::Nothing,
        }
    }

    pub(super) fn rows(&mut self) -> &mut scattered::Scattered<slot::Row> {
        &mut self.rows
    }

    pub(super) fn positions(&mut self) -> &mut scattered::Scattered<slot::Position> {
        &mut self.positions
    }

    // Only the latest FTRAN's spike may be used, and only once.
    pub(super) fn keep_spike_for(
        &mut self,
        route: route::Route,
    ) -> Result<(), session::InvariantError> {
        if matches!(route, route::Route::Sweep(_)) && self.rows.tracking() == scattered::Index::Lost
        {
            self.rows.extract_tidy_entries_into(&mut self.spike);
        } else {
            self.rows.tidy();
            self.rows.copy_entries_into(&mut self.spike)?;
        }
        self.held = Held::Spike;
        Ok(())
    }

    pub(super) fn discard_spike(&mut self) {
        self.held = Held::Nothing;
    }

    pub(super) fn take_spike(&mut self) -> Result<Spike<'_>, session::InvariantError> {
        if self.held != Held::Spike {
            return Err(session::InvariantError {
                at: &"scratch::take_spike without a kept spike",
            });
        }

        self.held = Held::Nothing;
        Ok(Spike {
            entries: &self.spike,
            positions: &mut self.positions,
        })
    }
}

pub(super) struct Spike<'a> {
    pub(super) entries: &'a [(slot::Row, f64)],
    pub(super) positions: &'a mut scattered::Scattered<slot::Position>,
}

// Whether the scratch holds a spike the next update may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Spike,
    Nothing,
}
