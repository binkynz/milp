//! Typed dense slot identifiers for LP variables, rows, basis positions, and columns.
//!
//! Structural column and row coordinates reuse [`milp_core::coord::LpCol`] and
//! [`milp_core::coord::LpRow`] directly so coordinate spaces align across workspace crates.
//! Reduced presolve coordinates (`ReducedCol`, `ReducedRow`) and sifting subset
//! coordinates (`SubCol`) are distinct `#[repr(transparent)]` `u32` wrappers so index
//! spaces can never be mixed at compile time.

pub use milp_core::coord::{LpCol, LpRow};
use milp_core::index::define_index_id;

use crate::error::{Error, TableKind};

define_index_id! {
    /// Slot position inside the active basis (`0..row_count`).
    pub struct Position;
}

define_index_id! {
    /// Extended column index spanning structural variables and logical slacks.
    pub struct Col;
}

define_index_id! {
    /// Column index in a presolved reduced LP model (`0..reduced_var_count`).
    pub(crate) struct ReducedCol;
}

define_index_id! {
    /// Row index in a presolved reduced LP model (`0..reduced_row_count`).
    pub(crate) struct ReducedRow;
}

define_index_id! {
    /// Active subset column index inside sifting pricing views.
    pub(crate) struct SubCol;
}

/// Classification of an extended column index as structural variable or row logical.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColumnKind {
    /// Original decision variable `x[col]`.
    Structural(LpCol),
    /// Row logical activity variable `s[row] = sum_j A[row, j] x[j]`.
    Logical(LpRow),
}

impl Col {
    /// Returns the checked total extended column count (`var_count + row_count <= u32::MAX`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::CapacityExceeded`] when `var_count + row_count > u32::MAX`.
    #[inline]
    pub(crate) fn checked_total(var_count: usize, row_count: usize) -> Result<Col, Error> {
        let total = var_count
            .checked_add(row_count)
            .ok_or(Error::CapacityExceeded {
                kind: TableKind::StateCols,
                count: usize::MAX,
                max: u32::MAX,
            })?;
        TableKind::StateCols.key_from_usize(total)
    }
}

/// Converts a structural [`LpCol`] into its extended [`Col`] index.
#[inline]
#[must_use]
pub const fn structural_col(col: LpCol) -> Col {
    Col::new(col.get())
}

/// Converts a row logical [`LpRow`] into its extended [`Col`] index.
///
/// # Errors
///
/// Returns [`Error::CapacityExceeded`] when `var_count + row.index()` exceeds `u32::MAX`.
#[inline]
pub fn logical_col(var_count: usize, row: LpRow) -> Result<Col, Error> {
    let raw = var_count
        .checked_add(row.index())
        .ok_or(Error::CapacityExceeded {
            kind: TableKind::StateCols,
            count: usize::MAX,
            max: u32::MAX,
        })?;
    TableKind::StateCols.key_from_usize(raw)
}

/// Classifies `col` as structural or logical given `(var_count, row_count)`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] when `col` is outside `0..var_count + row_count`.
#[inline]
pub fn classify_col(var_count: usize, row_count: usize, col: Col) -> Result<ColumnKind, Error> {
    let idx = col.index();
    if idx < var_count {
        return Ok(ColumnKind::Structural(
            TableKind::StateCols.key_from_usize(idx)?,
        ));
    }
    let row_idx = idx - var_count;
    if row_idx < row_count {
        return Ok(ColumnKind::Logical(
            TableKind::StateRows.key_from_usize(row_idx)?,
        ));
    }
    Err(Error::DimensionMismatch)
}

#[cfg(test)]
mod tests;
