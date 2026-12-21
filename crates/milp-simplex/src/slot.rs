//! Internal dense slot and opaque identity keys (`Var`, `Row`, `Position`, `Eta`, `Identity`).

use std::sync::atomic::{AtomicU64, Ordering};

use milp_core::index;

use crate::model::{column, row};

static NEXT_IDENTITY: AtomicU64 = AtomicU64::new(1);

/// Opaque identity token tagging engine marks, holds, and snapshots so tokens from one engine
/// instance are never accepted by another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Identity(u64);

impl Identity {
    pub(crate) fn fresh() -> Identity {
        Identity(NEXT_IDENTITY.fetch_add(1, Ordering::Relaxed))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Var(u32);

impl index::Key for Var {
    fn slot(self) -> usize {
        self.0 as usize
    }

    fn from_slot(slot: u32) -> Var {
        Var(slot)
    }
}

impl From<column::Id> for Var {
    fn from(column: column::Id) -> Var {
        Var(column.get())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Row(u32);

impl index::Key for Row {
    fn slot(self) -> usize {
        self.0 as usize
    }

    fn from_slot(slot: u32) -> Row {
        Row(slot)
    }
}

impl From<row::Id> for Row {
    fn from(row: row::Id) -> Row {
        Row(row.get())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Position(u32);

impl index::Key for Position {
    fn slot(self) -> usize {
        self.0 as usize
    }

    fn from_slot(slot: u32) -> Position {
        Position(slot)
    }
}

// An eta's place in its file: the order etas were created in, which is the order solves apply
// them in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Eta(u32);

impl index::Key for Eta {
    fn slot(self) -> usize {
        self.0 as usize
    }

    fn from_slot(slot: u32) -> Eta {
        Eta(slot)
    }
}
