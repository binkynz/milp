//! Column and row coordinates of the spaces that presolve and block decomposition map between.
//!
//! One pass reads `Orig*` and writes `Presolved*`. The names are relative to that pass: what one
//! pass presolved, the next may read as its original.

use crate::index;
use crate::problem::{column, constraint};

index::define_slot_id! {
    /// Column of the problem a presolve pass read.
    pub struct OrigCol(column::Id);
}

index::define_slot_id! {
    /// Column of the problem a presolve pass emitted.
    pub struct PresolvedCol(column::Id);
}

index::define_slot_id! {
    /// Column of one independent block split off a problem.
    pub struct BlockCol(column::Id);
}

index::define_slot_id! {
    /// Constraint of the problem a presolve pass read.
    pub struct OrigRow(constraint::Id);
}

index::define_slot_id! {
    /// Constraint of the problem a presolve pass emitted.
    pub struct PresolvedRow(constraint::Id);
}
