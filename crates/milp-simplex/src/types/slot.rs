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

/// Converts `value` into a `u32` slot index, returning [`Error::Capacity`] on overflow.
#[expect(
    clippy::redundant_pub_crate,
    reason = "private module cannot use pub under unreachable_pub"
)]
pub(crate) fn checked_u32(value: usize, table: TableKind) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::Capacity(CapacityError::u32_overflow(table, value)))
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

/// Sparse ray hint pairing typed index keys with floating-point magnitudes using total float
/// equality so outcomes deriving `PartialEq` stay consistent with `-0.0` / `NaN`.
#[derive(Clone, Debug)]
pub struct RayHint<K>(Vec<(K, f64)>);

impl<K> RayHint<K> {
    /// Wraps a sparse `(key, value)` hint vector.
    #[must_use]
    pub const fn new(entries: Vec<(K, f64)>) -> Self {
        Self(entries)
    }

    /// Borrowed slice view of the sparse hint entries.
    #[must_use]
    pub fn as_slice(&self) -> &[(K, f64)] {
        &self.0
    }

    /// Unwraps the inner vector.
    #[must_use]
    pub fn into_vec(self) -> Vec<(K, f64)> {
        self.0
    }
}

impl<K> std::ops::Deref for RayHint<K> {
    type Target = [(K, f64)];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<K> AsRef<[(K, f64)]> for RayHint<K> {
    fn as_ref(&self) -> &[(K, f64)] {
        &self.0
    }
}

impl<K> From<Vec<(K, f64)>> for RayHint<K> {
    fn from(entries: Vec<(K, f64)>) -> Self {
        Self(entries)
    }
}

impl<K: PartialEq> PartialEq for RayHint<K> {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(&other.0)
                .all(|((ka, xa), (kb, xb))| ka == kb && xa.total_cmp(xb).is_eq())
    }
}

impl<K: Eq> Eq for RayHint<K> {}
