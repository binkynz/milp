//! Compressed sparse storage ([`Lines`], [`Matrix`]) and O(nnz) [`Scattered`] accumulators.
//!
//! All major offsets are validated against `u32::MAX` on construction and converted exclusively
//! through a single internal `line_range` helper built on [`crate::util::u32_to_usize`]. Minor
//! indices and accumulator keys are sealed [`Key`] types so row and column spaces cannot mix.

mod scattered;

use std::ops::Range;

pub use self::scattered::Scattered;
use crate::index::Key;
use crate::util::u32_to_usize;

/// Errors returned when constructing or mutating sparse storage or accumulators.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// A compressed offset table or line count would exceed `u32::MAX`.
    #[error("{kind} count {count} exceeds maximum {max}")]
    CapacityExceeded {
        /// Human-readable table role (for example, `"lines"` or `"nonzeros"`).
        kind: &'static str,
        /// Observed element count.
        count: usize,
        /// Maximum supported count (`u32::MAX`).
        max: u32,
    },
    /// A minor index or accumulator key fell outside `0..limit`.
    #[error("sparse index {index} is outside 0..{limit}")]
    IndexOutOfRange {
        /// Out-of-bounds raw slot index.
        index: u32,
        /// Exclusive upper bound.
        limit: u32,
    },
}

fn checked_u32(kind: &'static str, count: usize) -> Result<u32, Error> {
    u32::try_from(count).map_err(|_| Error::CapacityExceeded {
        kind,
        count,
        max: u32::MAX,
    })
}

/// Compressed sparse collection of lines indexed by `0..line_count`, storing `(I, V)` entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lines<I, V> {
    starts: Vec<u32>,
    indices: Vec<I>,
    values: Vec<V>,
    major_count: u32,
    minor_count: u32,
}

impl<I, V> Lines<I, V> {
    /// Creates an empty compressed table whose minor indices lie in `0..minor_count`.
    #[must_use]
    pub fn new(minor_count: u32) -> Self {
        Self {
            starts: vec![0],
            indices: Vec::new(),
            values: Vec::new(),
            major_count: 0,
            minor_count,
        }
    }

    /// Creates an empty compressed table with preallocated line and nonzero capacity.
    #[must_use]
    pub fn with_capacity(minor_count: u32, line_capacity: usize, nnz_capacity: usize) -> Self {
        let mut starts = Vec::with_capacity(line_capacity.saturating_add(1));
        starts.push(0);
        Self {
            starts,
            indices: Vec::with_capacity(nnz_capacity),
            values: Vec::with_capacity(nnz_capacity),
            major_count: 0,
            minor_count,
        }
    }

    /// Returns the number of stored major lines.
    #[must_use]
    pub const fn line_count(&self) -> u32 {
        self.major_count
    }

    /// Returns the exclusive upper bound on minor indices.
    #[must_use]
    pub const fn minor_count(&self) -> u32 {
        self.minor_count
    }

    /// Returns the total number of stored nonzero entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Returns `true` when zero entries are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    fn line_range(&self, line: usize) -> Option<Range<usize>> {
        let begin = *self.starts.get(line)?;
        let end = *self.starts.get(line.checked_add(1)?)?;
        Some(u32_to_usize(begin)..u32_to_usize(end))
    }

    /// Returns the `(indices, values)` slices stored in `line`, or `None` if out of bounds.
    #[must_use]
    pub fn line(&self, line: u32) -> Option<(&[I], &[V])> {
        let range = self.line_range(u32_to_usize(line))?;
        Some((self.indices.get(range.clone())?, self.values.get(range)?))
    }

    /// Returns the number of entries in `line`, or `0` if out of bounds.
    #[must_use]
    pub fn line_len(&self, line: u32) -> usize {
        self.line_range(u32_to_usize(line))
            .map_or(0, |range| range.len())
    }
}

impl<I: Key, V> Lines<I, V> {
    /// Appends one major line of `(minor_index, value)` entries and returns its zero-based index.
    ///
    /// # Errors
    ///
    /// Returns [`Error::IndexOutOfRange`] if any minor index is `>= minor_count`, or
    /// [`Error::CapacityExceeded`] if the line count or total nonzeros would exceed `u32::MAX`.
    pub fn push_line(&mut self, entries: impl IntoIterator<Item = (I, V)>) -> Result<u32, Error> {
        let line_id = checked_u32("lines", self.starts.len().saturating_sub(1))?;
        let saved_len = self.indices.len();
        for (index, value) in entries {
            if index.get() >= self.minor_count {
                self.indices.truncate(saved_len);
                self.values.truncate(saved_len);
                return Err(Error::IndexOutOfRange {
                    index: index.get(),
                    limit: self.minor_count,
                });
            }
            self.indices.push(index);
            self.values.push(value);
        }
        let end = checked_u32("nonzeros", self.indices.len())?;
        let next_count = self
            .major_count
            .checked_add(1)
            .ok_or(Error::CapacityExceeded {
                kind: "lines",
                count: self.starts.len(),
                max: u32::MAX,
            })?;
        self.starts.push(end);
        self.major_count = next_count;
        Ok(line_id)
    }

    /// Builds the transposed compressed representation with major indices typed as `L`.
    ///
    /// Entries within each transposed line appear in ascending major index order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CapacityExceeded`] if line or nonzero counts exceed `u32::MAX`.
    pub fn transpose<L: Key>(&self) -> Result<Lines<L, V>, Error>
    where
        V: Copy,
    {
        let major_count = checked_u32("lines", self.starts.len().saturating_sub(1))?;
        let new_lines = u32_to_usize(self.minor_count);
        let nnz = self.indices.len();
        let _ = checked_u32("nonzeros", nnz)?;

        let mut counts = vec![0_u32; new_lines];
        for idx in &self.indices {
            if let Some(count) = counts.get_mut(u32_to_usize(idx.get())) {
                *count = count.saturating_add(1);
            }
        }

        let mut starts = Vec::with_capacity(new_lines.saturating_add(1));
        let mut cursor = Vec::with_capacity(new_lines);
        let mut offset = 0_u32;
        starts.push(0);
        for count in counts {
            cursor.push(offset);
            offset = offset.saturating_add(count);
            starts.push(offset);
        }

        let mut slots: Vec<Option<(L, V)>> = vec![None; nnz];
        for line in 0..major_count {
            let line_key = L::from_index(line);
            if let Some((indices, values)) = self.line(line) {
                for (minor, value) in indices.iter().zip(values.iter()) {
                    if let Some(pos) = cursor.get_mut(u32_to_usize(minor.get())) {
                        let dst = u32_to_usize(*pos);
                        if let Some(slot) = slots.get_mut(dst) {
                            *slot = Some((line_key, *value));
                        }
                        *pos = pos.saturating_add(1);
                    }
                }
            }
        }

        let (indices, values): (Vec<L>, Vec<V>) = slots.into_iter().flatten().unzip();
        Ok(Lines {
            starts,
            indices,
            values,
            major_count: self.minor_count,
            minor_count: major_count,
        })
    }
}

/// Dual CSC/CSR sparse matrix exposing typed column and row views.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matrix<R, C, V> {
    by_col: Lines<R, V>,
    by_row: Lines<C, V>,
}

impl<R: Key, C: Key, V: Copy> Matrix<R, C, V> {
    /// Constructs a dual CSC/CSR matrix from its column-major storage.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CapacityExceeded`] if row, column, or nonzero counts exceed `u32::MAX`.
    pub fn from_columns(by_col: Lines<R, V>) -> Result<Self, Error> {
        let by_row = by_col.transpose()?;
        Ok(Self { by_col, by_row })
    }

    /// Returns the number of rows.
    #[must_use]
    pub const fn row_count(&self) -> u32 {
        self.by_col.minor_count()
    }

    /// Returns the number of columns.
    #[must_use]
    pub const fn col_count(&self) -> u32 {
        self.by_row.minor_count()
    }

    /// Returns the total number of stored entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.by_col.nnz()
    }

    /// Returns the `(rows, values)` slices for column `col`, or `None` if out of bounds.
    #[must_use]
    pub fn col(&self, col: C) -> Option<(&[R], &[V])> {
        self.by_col.line(col.get())
    }

    /// Returns the `(cols, values)` slices for row `row`, or `None` if out of bounds.
    #[must_use]
    pub fn row(&self, row: R) -> Option<(&[C], &[V])> {
        self.by_row.line(row.get())
    }

    /// Returns the underlying column-major storage.
    #[must_use]
    pub const fn by_col(&self) -> &Lines<R, V> {
        &self.by_col
    }

    /// Returns the underlying row-major storage.
    #[must_use]
    pub const fn by_row(&self) -> &Lines<C, V> {
        &self.by_row
    }
}
