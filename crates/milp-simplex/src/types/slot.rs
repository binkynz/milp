//! Strongly typed `u32` slot identifiers separating model, extended, basis, and cut spaces.

use milp_core::index::{CapacityError, TableKind, define_index_id};
use milp_core::util::u32_to_usize;

use super::error::Error;

define_index_id! {
    /// Structural variable index in the immutable base LP model (`0..var_count`).
    pub struct LpCol;
}

define_index_id! {
    /// Constraint row index in the immutable base LP model (`0..row_count`).
    pub struct LpRow;
}

define_index_id! {
    /// Extended column index: structural (`0..var_count`), then logical (`var_count..var_count + row_count`).
    pub struct Col;
}

define_index_id! {
    /// Row position inside a square basis matrix (`0..row_count`).
    pub struct Position;
}

define_index_id! {
    /// Identifier of an incrementally appended cut row in [`crate::lp::CutRows`].
    pub struct CutId;
}

/// Classification of an extended [`Col`] into structural or logical space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ColumnKind {
    /// Structural decision variable in the base model.
    Structural(LpCol),
    /// Logical slack/surplus variable associated with a base constraint row.
    Logical(LpRow),
}

/// Maps a structural variable [`LpCol`] into extended [`Col`] space.
#[must_use]
pub const fn structural_col(col: LpCol) -> Col {
    Col::new(col.get())
}

/// Maps a row logical variable [`LpRow`] into extended [`Col`] space.
///
/// # Errors
///
/// Returns [`Error::Capacity`] if `var_count + row.index()` overflows `u32`.
pub fn logical_col(var_count: usize, row: LpRow) -> Result<Col, Error> {
    let base = u32::try_from(var_count)
        .map_err(|_| CapacityError::u32_overflow(TableKind::Columns, var_count))?;
    let raw = base.checked_add(row.get()).ok_or_else(|| {
        CapacityError::u32_overflow(TableKind::Columns, var_count.saturating_add(row.index()))
    })?;
    Ok(Col::new(raw))
}

/// Classifies an extended [`Col`] relative to `(var_count, row_count)`, returning `None` if out of range.
#[must_use]
pub fn classify_col(var_count: usize, row_count: usize, col: Col) -> Option<ColumnKind> {
    let idx = col.index();
    if idx < var_count {
        return Some(ColumnKind::Structural(LpCol::new(col.get())));
    }
    let offset = idx.checked_sub(var_count)?;
    if offset < row_count {
        let raw = u32::try_from(offset).ok()?;
        debug_assert_eq!(u32_to_usize(raw), offset);
        Some(ColumnKind::Logical(LpRow::new(raw)))
    } else {
        None
    }
}
