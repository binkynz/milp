//! Reusable FTRAN/BTRAN work vectors and single-use spike handoff for Forrest-Tomlin updates, because keeping the spike lifecycle explicit prevents stale updates.

use crate::sparse::scattered;
use crate::{index, invariant};

// Work vectors for the solves, and the partially transformed spike an FTRAN keeps for the
// Forrest-Tomlin update that follows it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Scratch {
    rows: scattered::Scattered<index::Row>,
    positions: scattered::Scattered<index::Position>,
    spike: Vec<(index::Row, f64)>,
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

    pub(super) fn rows(&mut self) -> &mut scattered::Scattered<index::Row> {
        &mut self.rows
    }

    pub(super) fn positions(&mut self) -> &mut scattered::Scattered<index::Position> {
        &mut self.positions
    }

    // Only the latest FTRAN's spike may be used, and only once.
    pub(super) fn keep_spike(&mut self) -> Result<(), invariant::Error> {
        self.rows.tidy();
        self.rows.copy_entries_into(&mut self.spike)?;
        self.held = Held::Spike;
        Ok(())
    }

    pub(super) fn discard_spike(&mut self) {
        self.held = Held::Nothing;
    }

    pub(super) fn take_spike(
        &mut self,
    ) -> Result<
        (
            &[(index::Row, f64)],
            &mut scattered::Scattered<index::Position>,
        ),
        invariant::Error,
    > {
        if self.held != Held::Spike {
            return Err(invariant::Error {
                at: "scratch::take_spike without a kept spike",
            });
        }

        self.held = Held::Nothing;
        Ok((&self.spike, &mut self.positions))
    }
}

// Whether the scratch holds a spike the next update may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Spike,
    Nothing,
}
