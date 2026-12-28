//! Encapsulated compressed sparse line storage, dual CSC/CSR matrices, bitmaps,
//! and sparse scatter accumulators.
//!
//! [`Lines`] stores either compressed sparse columns (CSC) or compressed sparse rows
//! (CSR) using validated `u32` offsets (`starts`), typed indices (`indices`), and
//! aligned payloads (`values`). Every slice lookup passes through a single private
//! `Lines::line_range` helper built on [`milp_core::util::u32_to_usize`].

mod bitmap;
mod scattered;

use std::ops::Range;

use milp_core::index::Key;
use milp_core::util::u32_to_usize;

pub use self::bitmap::Bitmap;
pub use self::scattered::Scattered;
use crate::error::Error;
use crate::slot::{self, Row, Var};

/// Compressed sparse line storage (CSC when `I = Row`, CSR when `I = Var`).
#[derive(Clone, Debug)]
pub struct Lines<I, V> {
    starts: Vec<u32>,
    indices: Vec<I>,
    values: Vec<V>,
}

impl<I, V> Lines<I, V> {
    /// Creates an empty sparse line container with zero lines and zero nonzeros.
    #[must_use]
    pub fn empty() -> Lines<I, V> {
        Lines {
            starts: vec![0],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Creates a sparse line container with `line_count` empty lines.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CapacityExceeded`] if `line_count >= u32::MAX`.
    pub fn empty_with_lines(line_count: usize) -> Result<Lines<I, V>, Error> {
        let _ = slot::checked_len("sparse.lines", line_count)?;
        let len = line_count.checked_add(1).ok_or(Error::CapacityExceeded {
            kind: "sparse.starts",
            count: usize::MAX,
            max: u32::MAX,
        })?;
        Ok(Lines {
            starts: vec![0; len],
            indices: Vec::new(),
            values: Vec::new(),
        })
    }

    /// Builds a validated [`Lines`] container from raw compressed arrays.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when array lengths or offset monotonicity
    /// are invalid, or [`Error::CapacityExceeded`] when counts exceed `u32::MAX`.
    pub fn from_parts(
        starts: Vec<u32>,
        indices: Vec<I>,
        values: Vec<V>,
    ) -> Result<Lines<I, V>, Error> {
        if starts.is_empty() || indices.len() != values.len() {
            return Err(Error::DimensionMismatch);
        }
        let line_count = starts.len() - 1;
        let _ = slot::checked_len("sparse.lines", line_count)?;
        let nnz = slot::checked_len("sparse.nnz", indices.len())?;

        if starts.first() != Some(&0) || starts.last() != Some(&nnz) {
            return Err(Error::DimensionMismatch);
        }
        for pair in starts.windows(2) {
            if let [lo, hi] = pair
                && lo > hi
            {
                return Err(Error::DimensionMismatch);
            }
        }
        Ok(Lines {
            starts,
            indices,
            values,
        })
    }

    /// Builds a validated [`Lines`] container from `(line, index, value)` triplets.
    ///
    /// Within each line, entries are sorted deterministically by ascending `index`
    /// and duplicate `(line, index)` pairs are rejected.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CapacityExceeded`] when counts exceed `u32::MAX`,
    /// [`Error::DimensionMismatch`] when a line key is out of bounds, or
    /// [`Error::DuplicateEntry`] when a line contains a repeated index.
    pub fn from_triplets<K>(line_count: usize, entries: &[(K, I, V)]) -> Result<Lines<I, V>, Error>
    where
        K: Key,
        I: Copy + Ord,
        V: Copy,
    {
        let _ = slot::checked_len("sparse.lines", line_count)?;
        let nnz = slot::checked_len("sparse.nnz", entries.len())?;
        let starts_len = line_count.checked_add(1).ok_or(Error::CapacityExceeded {
            kind: "sparse.starts",
            count: usize::MAX,
            max: u32::MAX,
        })?;

        let mut counts = vec![0_u32; line_count];
        for &(line, _, _) in entries {
            let slot_count = counts
                .get_mut(line.index())
                .ok_or(Error::DimensionMismatch)?;
            *slot_count = slot_count.checked_add(1).ok_or(Error::CapacityExceeded {
                kind: "sparse.line_nnz",
                count: entries.len(),
                max: u32::MAX,
            })?;
        }

        let mut starts = Vec::with_capacity(starts_len);
        starts.push(0);
        let mut running = 0_u32;
        for &count in &counts {
            running = running.checked_add(count).ok_or(Error::CapacityExceeded {
                kind: "sparse.nnz",
                count: entries.len(),
                max: u32::MAX,
            })?;
            starts.push(running);
        }

        let mut buckets: Vec<Vec<(I, V)>> = Vec::with_capacity(line_count);
        for &count in &counts {
            buckets.push(Vec::with_capacity(u32_to_usize(count)));
        }
        for &(line, idx, val) in entries {
            let bucket = buckets
                .get_mut(line.index())
                .ok_or(Error::DimensionMismatch)?;
            bucket.push((idx, val));
        }

        let mut indices = Vec::with_capacity(u32_to_usize(nnz));
        let mut values = Vec::with_capacity(u32_to_usize(nnz));

        for mut bucket in buckets {
            bucket.sort_by_key(|&(idx, _)| idx);
            for pair in bucket.windows(2) {
                if let [(prev, _), (next, _)] = pair
                    && prev == next
                {
                    return Err(Error::DuplicateEntry);
                }
            }
            for (idx, val) in bucket {
                indices.push(idx);
                values.push(val);
            }
        }

        Lines::from_parts(starts, indices, values)
    }

    /// Returns the number of compressed lines (columns in CSC, rows in CSR).
    #[must_use]
    pub fn line_count(&self) -> usize {
        self.starts.len().saturating_sub(1)
    }

    /// Returns the total number of stored nonzero entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Returns `true` when no nonzero entries are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Returns the raw compressed offset array (`length == line_count + 1`).
    #[must_use]
    pub fn starts(&self) -> &[u32] {
        &self.starts
    }

    /// Returns the raw flattened index array.
    #[must_use]
    pub fn indices(&self) -> &[I] {
        &self.indices
    }

    /// Returns the raw flattened value array.
    #[must_use]
    pub fn values(&self) -> &[V] {
        &self.values
    }

    /// Single checked conversion from `u32` line offsets into a slice `Range<usize>`.
    #[inline]
    fn line_range(&self, line: usize) -> Option<Range<usize>> {
        let start = u32_to_usize(*self.starts.get(line)?);
        let end = u32_to_usize(*self.starts.get(line.checked_add(1)?)?);
        (start <= end && end <= self.indices.len() && end <= self.values.len())
            .then_some(start..end)
    }

    /// Returns the `(indices, values)` slices for `line`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn line(&self, line: usize) -> Option<(&[I], &[V])> {
        let range = self.line_range(line)?;
        Some((self.indices.get(range.clone())?, self.values.get(range)?))
    }

    /// Returns the `(indices, values)` slices for typed key `key`.
    #[inline]
    #[must_use]
    pub fn line_key<K: Key>(&self, key: K) -> Option<(&[I], &[V])> {
        self.line(key.index())
    }

    /// Returns an iterator yielding `(index, value)` pairs for `line`.
    #[must_use]
    pub fn line_iter(&self, line: usize) -> Option<impl Iterator<Item = (I, V)> + '_>
    where
        I: Copy,
        V: Copy,
    {
        let (indices, values) = self.line(line)?;
        Some(indices.iter().copied().zip(values.iter().copied()))
    }

    /// Returns the number of entries stored in `line`, or `0` if out of bounds.
    #[must_use]
    pub fn line_len(&self, line: usize) -> usize {
        self.line_range(line).map_or(0, |range| range.len())
    }

    /// Returns the maximum entry count across all lines (`0` when empty).
    #[must_use]
    pub fn max_line_len(&self) -> usize {
        (0..self.line_count())
            .map(|line| self.line_len(line))
            .max()
            .unwrap_or(0)
    }

    /// Iterates over `(line_index, indices, values)` across all lines in ascending order.
    pub fn all_lines(&self) -> impl Iterator<Item = (usize, &[I], &[V])> + '_ {
        (0..self.line_count()).filter_map(|line| {
            let (indices, values) = self.line(line)?;
            Some((line, indices, values))
        })
    }

    /// Transposes `self` into a compressed container indexed along the opposite axis.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CapacityExceeded`] when counts exceed `u32::MAX`,
    /// [`Error::DimensionMismatch`] when an index exceeds `target_count`, or
    /// [`Error::DuplicateEntry`] when duplicate coordinates are encountered.
    pub fn transpose<L: Key>(&self, target_count: usize) -> Result<Lines<L, V>, Error>
    where
        I: Key,
        V: Copy,
    {
        let _ = slot::checked_len("sparse.lines", target_count)?;
        let _ = slot::checked_len("sparse.nnz", self.indices.len())?;

        let mut buckets: Vec<Vec<(L, V)>> = (0..target_count).map(|_| Vec::new()).collect();
        for (line_idx, indices, values) in self.all_lines() {
            let target_key = slot::key_from_usize::<L>("sparse.lines", line_idx)?;
            for (&idx, &val) in indices.iter().zip(values) {
                let bucket = buckets
                    .get_mut(idx.index())
                    .ok_or(Error::DimensionMismatch)?;
                bucket.push((target_key, val));
            }
        }

        let starts_len = target_count.checked_add(1).ok_or(Error::CapacityExceeded {
            kind: "sparse.starts",
            count: usize::MAX,
            max: u32::MAX,
        })?;
        let mut starts = Vec::with_capacity(starts_len);
        starts.push(0);
        let mut indices = Vec::with_capacity(self.indices.len());
        let mut values = Vec::with_capacity(self.values.len());
        let mut running = 0_u32;

        for mut bucket in buckets {
            bucket.sort_by_key(|&(key, _)| key);
            for pair in bucket.windows(2) {
                if let [(prev, _), (next, _)] = pair
                    && prev == next
                {
                    return Err(Error::DuplicateEntry);
                }
            }
            let len_u32 = slot::checked_len("sparse.line_nnz", bucket.len())?;
            running = running
                .checked_add(len_u32)
                .ok_or(Error::CapacityExceeded {
                    kind: "sparse.nnz",
                    count: self.indices.len(),
                    max: u32::MAX,
                })?;
            starts.push(running);
            for (key, val) in bucket {
                indices.push(key);
                values.push(val);
            }
        }

        Lines::from_parts(starts, indices, values)
    }
}

/// Dual-indexed sparse matrix storing synchronized CSC (`by_col`) and CSR (`by_row`) views.
#[derive(Clone, Debug)]
pub struct Matrix<V> {
    by_col: Lines<Row, V>,
    by_row: Lines<Var, V>,
}

impl<V> Matrix<V> {
    /// Builds a synchronized CSC/CSR matrix from `(row, var, value)` triplets.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if any coordinate is out of bounds,
    /// [`Error::DuplicateEntry`] if a `(row, var)` pair repeats, or
    /// [`Error::CapacityExceeded`] if counts exceed `u32::MAX`.
    pub fn from_triplets(
        row_count: usize,
        var_count: usize,
        entries: &[(Row, Var, V)],
    ) -> Result<Matrix<V>, Error>
    where
        V: Copy,
    {
        let _ = slot::checked_len("matrix.rows", row_count)?;
        let _ = slot::checked_len("matrix.vars", var_count)?;

        for &(row, var, _) in entries {
            if row.index() >= row_count || var.index() >= var_count {
                return Err(Error::DimensionMismatch);
            }
        }

        let by_row = Lines::from_triplets(row_count, entries)?;
        let by_col = by_row.transpose::<Row>(var_count)?;
        Ok(Matrix { by_col, by_row })
    }

    /// Creates an empty matrix with the given dimensions and zero nonzeros.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CapacityExceeded`] if either dimension exceeds `u32::MAX - 1`.
    pub fn empty(row_count: usize, var_count: usize) -> Result<Matrix<V>, Error> {
        Ok(Matrix {
            by_col: Lines::empty_with_lines(var_count)?,
            by_row: Lines::empty_with_lines(row_count)?,
        })
    }

    /// Returns the number of rows.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.by_row.line_count()
    }

    /// Returns the number of columns (variables).
    #[must_use]
    pub fn var_count(&self) -> usize {
        self.by_col.line_count()
    }

    /// Returns the total number of stored nonzero entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.by_col.nnz()
    }

    /// Returns `true` when the matrix stores no nonzero entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_col.is_empty()
    }

    /// Returns the column-compressed (CSC) view.
    #[must_use]
    pub const fn by_col(&self) -> &Lines<Row, V> {
        &self.by_col
    }

    /// Returns the row-compressed (CSR) view.
    #[must_use]
    pub const fn by_row(&self) -> &Lines<Var, V> {
        &self.by_row
    }

    /// Returns `(rows, values)` for column `var`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn col(&self, var: Var) -> Option<(&[Row], &[V])> {
        self.by_col.line_key(var)
    }

    /// Returns `(vars, values)` for row `row`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn row(&self, row: Row) -> Option<(&[Var], &[V])> {
        self.by_row.line_key(row)
    }

    /// Returns the nonzero count in column `var`.
    #[must_use]
    pub fn col_len(&self, var: Var) -> usize {
        self.by_col.line_len(var.index())
    }

    /// Returns the nonzero count in row `row`.
    #[must_use]
    pub fn row_len(&self, row: Row) -> usize {
        self.by_row.line_len(row.index())
    }
}

#[cfg(test)]
mod tests;
