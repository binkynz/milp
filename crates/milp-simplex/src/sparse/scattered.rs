//! Scattered vectors with pattern tracking.
//!
//! Members held as a bitmap; a tracked pattern is put in slot order by a pass over its members' words or via a 2-level `O(N / 4096)` summary bitset when sparse over large dimensions, an untracked one is rebuilt by a scan of the values, and `tidy_dense` keeps a bitmap-free sorted index (`Index::Listed`) below 3/4 density or switches to a branchless count-only dense scan (`Index::Lost`) via sampled dense detection, 8-slot bitmask tidying, and zero-sweep `mark_zeroed`.
//!
//! # References
//!
//! - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and how to exploit it. Computational Optimization and Applications 32(3):259-283.
//! - I. S. Duff, A. M. Erisman, J. K. Reid (1986). Direct Methods for Sparse Matrices. Oxford University Press (Clarendon Press), Oxford.

mod tidy;

use crate::sparse::bitmap;
use crate::{policy, session};

#[derive(Clone, Debug)]
pub(crate) struct Scattered<I> {
    value: Vec<f64>,
    member: bitmap::Bitmap,
    sort_summary: Vec<u64>,
    index: Vec<I>,
    dense_count: usize,
    member_state: MemberBitmap,
    tracking: Index,
    pattern: Pattern,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemberBitmap {
    Clear,
    Populated,
}

impl<I: PartialEq> PartialEq for Scattered<I> {
    fn eq(&self, other: &Self) -> bool {
        self.tracking == other.tracking
            && self.dense_count == other.dense_count
            && self.index == other.index
            && self.member == other.member
            && self.value == other.value
    }
}

// Whether a vector's index lists every member (with or without the membership bitmap), or a dense
// write has left the index incomplete.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Index {
    Exact,
    Listed,
    Lost,
}

// Whether the tracked pattern is sorted in ascending slot order with sub-tolerance entries
// zeroed and dropped, so every slot outside `index` holds `+0.0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pattern {
    Tidy,
    Dirty,
}

// How an addition is recorded: Sparse tracks the touched index, Dense writes the value alone for
// callers that touch most entries anyway.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Sparse,
    Dense,
}

// Sorted input column to load directly into a cleared `Scattered` vector.
#[derive(Clone, Copy, Debug)]
pub(crate) enum SortedColumn<'a, I> {
    Single(I, f64),
    Slice(&'a [I], &'a [f64]),
}

impl<I: milp_core::index::Key + Ord> Scattered<I> {
    // Fast L1 sequential word scan threshold vs 2-level hierarchical summary threshold.
    const FLAT_WORDS_PER_ENTRY: usize = 8;
    const SUMMARY_WORDS_PER_ENTRY: usize = 2;
    const MIN_HIER_ENTRIES: usize = 64;

    pub(crate) fn new(size: u32) -> Scattered<I> {
        Scattered {
            value: vec![0.0; size as usize],
            member: bitmap::Bitmap::new(size),
            sort_summary: Vec::new(),
            index: Vec::new(),
            dense_count: 0,
            member_state: MemberBitmap::Clear,
            tracking: Index::Exact,
            pattern: Pattern::Tidy,
        }
    }

    pub(crate) fn count(&self) -> usize {
        if self.tracking == Index::Lost {
            self.dense_count
        } else {
            self.index.len()
        }
    }

    pub(crate) fn tracking(&self) -> Index {
        self.tracking
    }

    pub(crate) fn pattern(&self) -> Pattern {
        self.pattern
    }

    // Whether the vector is tidy and should be scanned densely through `values()` rather than
    // through `keys_slice()`.
    #[inline]
    pub(crate) fn is_dense_tidy(&self) -> bool {
        self.pattern == Pattern::Tidy
            && (self.tracking == Index::Lost
                || self.index.len().saturating_mul(4) >= self.value.len().saturating_mul(3))
    }

    // Whether the vector was written densely and has not yet been tidied.
    #[inline]
    pub(crate) fn is_dense_dirty(&self) -> bool {
        self.tracking == Index::Lost && self.pattern == Pattern::Dirty
    }

    // A tracked pattern's members are its keys, so a pattern with more keys than its members
    // have words empties the words whole.
    pub(crate) fn clear(&mut self) {
        if self.tracking != Index::Lost {
            if self.index.len().saturating_mul(4) >= self.value.len() {
                self.value.fill(0.0);
            } else {
                for key in &self.index {
                    if let Some(value) = self.value.get_mut(key.slot()) {
                        *value = 0.0;
                    }
                }
            }
        } else {
            self.value.fill(0.0);
        }
        if self.member_state == MemberBitmap::Populated {
            if self.tracking == Index::Exact && self.index.len() < self.member.words() {
                for key in &self.index {
                    self.member.remove(Scattered::<I>::bit(*key));
                }
            } else {
                self.member.clear();
            }
            self.member_state = MemberBitmap::Clear;
        }

        self.index.clear();
        self.dense_count = 0;
        self.tracking = Index::Exact;
        self.pattern = Pattern::Tidy;
    }

    pub(crate) fn resize(&mut self, size: u32) {
        self.clear();
        if self.value.len() != size as usize {
            self.value.resize(size as usize, 0.0);
            self.member.resize(size);
        }
    }

    pub(crate) fn value(&self, key: I) -> Option<f64> {
        self.value.get(key.slot()).copied()
    }

    pub(crate) fn keys_slice(&self) -> &[I] {
        &self.index
    }

    pub(crate) fn values(&self) -> &[f64] {
        &self.value
    }

    pub(crate) fn values_mut(&mut self) -> &mut [f64] {
        self.pattern = Pattern::Dirty;
        &mut self.value
    }

    pub(crate) fn set_lost(&mut self) {
        self.tracking = Index::Lost;
        self.dense_count = 0;
        self.pattern = Pattern::Dirty;
    }

    pub(crate) fn add(
        &mut self,
        key: I,
        delta: f64,
        mode: Mode,
    ) -> Result<(), session::InvariantError> {
        match mode {
            Mode::Sparse => self.add_sparse(key, delta),
            Mode::Dense => {
                let value = self
                    .value
                    .get_mut(key.slot())
                    .ok_or(session::InvariantError {
                        at: "scattered::add",
                    })?;
                *value += delta;
                self.tracking = Index::Lost;
                self.dense_count = 0;
                self.pattern = Pattern::Dirty;
                Ok(())
            }
        }
    }

    pub(crate) fn add_sparse(&mut self, key: I, delta: f64) -> Result<(), session::InvariantError> {
        self.restore_member();
        let value = self
            .value
            .get_mut(key.slot())
            .ok_or(session::InvariantError {
                at: "scattered::add",
            })?;

        if self.member.insert(Scattered::<I>::bit(key)) {
            self.index.push(key);
        }
        self.member_state = MemberBitmap::Populated;
        *value += delta;
        self.pattern = Pattern::Dirty;
        Ok(())
    }

    // Adds `value * scale` for each `(key, value)` pair in sparse mode, lifting the pattern flag
    // and buffer borrows outside the loop.
    #[inline]
    pub(crate) fn add_scaled_slice(
        &mut self,
        keys: &[I],
        values: &[f64],
        scale: f64,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "scattered::add_scaled_slice",
        };
        if keys.len() != values.len() {
            return Err(missing);
        }
        self.pattern = Pattern::Dirty;
        if !keys.is_empty() {
            self.restore_member();
            self.member_state = MemberBitmap::Populated;
        }
        let slot_values = &mut self.value;
        let member = &mut self.member;
        let index = &mut self.index;

        for (&key, &value) in keys.iter().zip(values) {
            let slot = slot_values.get_mut(key.slot()).ok_or(missing)?;
            // A nonzero slot is already a member, so only a zero one needs the bitmap.
            if *slot == 0.0 && member.insert(Scattered::<I>::bit(key)) {
                index.push(key);
            }
            *slot += value * scale;
        }
        Ok(())
    }

    pub(crate) fn sparse_parts_mut(&mut self) -> (&mut [f64], &mut bitmap::Bitmap, &mut Vec<I>) {
        self.restore_member();
        self.pattern = Pattern::Dirty;
        self.member_state = MemberBitmap::Populated;
        (&mut self.value, &mut self.member, &mut self.index)
    }

    // Borrows values and the sparse index on a cleared vector whose caller writes unique keys
    // without touching the membership bitmap (`Index::Listed`).
    pub(crate) fn listed_parts_mut(&mut self) -> (&mut [f64], &mut Vec<I>) {
        self.clear_member_bitmap();
        self.dense_count = 0;
        self.tracking = Index::Listed;
        self.pattern = Pattern::Dirty;
        (&mut self.value, &mut self.index)
    }

    // Marks an already-zeroed dense buffer clean without re-filling `value`, used after full
    // triangular sweeps that zero every slot they read.
    #[inline]
    pub(crate) fn mark_zeroed(&mut self) {
        debug_assert!(self.value.iter().all(|v| v.to_bits() == 0));
        self.clear_member_bitmap();
        self.index.clear();
        self.dense_count = 0;
        self.tracking = Index::Exact;
        self.pattern = Pattern::Tidy;
    }

    // Loads a tidy or tracked source vector into `self`, skipping bitmap and index population
    // when the consumer runs in `Mode::Dense`.
    pub(crate) fn load_for_mode(
        &mut self,
        other: &Scattered<I>,
        mode: Mode,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "scattered::load",
        };
        self.clear();
        if self.value.len() < other.value.len() {
            return Err(missing);
        }
        match mode {
            Mode::Dense => {
                self.set_lost();
                if other.tracking == Index::Lost {
                    if let Some(dst) = self.value.get_mut(..other.value.len()) {
                        dst.copy_from_slice(&other.value);
                    }
                } else {
                    for &key in &other.index {
                        let slot = key.slot();
                        let value = *other.value.get(slot).ok_or(missing)?;
                        *self.value.get_mut(slot).ok_or(missing)? = value;
                    }
                }
            }
            Mode::Sparse => {
                if other.tracking == Index::Lost {
                    for (slot, &value) in other.value.iter().enumerate() {
                        if value != 0.0 {
                            let key = I::from_slot(u32::try_from(slot).map_err(|_| missing)?);
                            self.add_sparse(key, value)?;
                        }
                    }
                } else if !other.index.is_empty() {
                    self.index.extend_from_slice(&other.index);
                    self.member_state = MemberBitmap::Populated;
                    self.pattern = Pattern::Dirty;
                    for &key in &other.index {
                        let slot = key.slot();
                        let value = *other.value.get(slot).ok_or(missing)?;
                        self.member.insert(Scattered::<I>::bit(key));
                        *self.value.get_mut(slot).ok_or(missing)? = value;
                    }
                }
            }
        }
        Ok(())
    }

    // Loads a column whose keys are unique and in strictly ascending slot order, writing directly
    // into `Exact` + `Tidy` in `Mode::Sparse` or `Lost` in `Mode::Dense`.
    pub(crate) fn load_sorted_column_for_mode(
        &mut self,
        column: SortedColumn<'_, I>,
        mode: Mode,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "scattered::load_sorted_column_for_mode",
        };
        if let SortedColumn::Slice(keys, values) = column
            && keys.len() != values.len()
        {
            return Err(missing);
        }
        self.clear();
        if mode == Mode::Dense {
            self.set_lost();
        }
        match column {
            SortedColumn::Single(key, value) => {
                let slot = self.value.get_mut(key.slot()).ok_or(missing)?;
                if value.abs() >= policy::ZERO || value.is_nan() {
                    *slot = value;
                    if mode == Mode::Sparse {
                        self.member.insert(Self::bit(key));
                        self.member_state = MemberBitmap::Populated;
                        self.index.push(key);
                    }
                }
            }
            SortedColumn::Slice(keys, values) => {
                debug_assert!(keys.windows(2).all(|pair| pair.first() < pair.last()));
                match mode {
                    Mode::Dense => {
                        for (&key, &value) in keys.iter().zip(values) {
                            let slot = self.value.get_mut(key.slot()).ok_or(missing)?;
                            if value.abs() >= policy::ZERO || value.is_nan() {
                                *slot = value;
                            }
                        }
                    }
                    Mode::Sparse => {
                        for (&key, &value) in keys.iter().zip(values) {
                            let slot = self.value.get_mut(key.slot()).ok_or(missing)?;
                            if value.abs() >= policy::ZERO || value.is_nan() {
                                *slot = value;
                                self.member.insert(Self::bit(key));
                                self.index.push(key);
                            }
                        }
                        if !self.index.is_empty() {
                            self.member_state = MemberBitmap::Populated;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // The tracked pattern, which may hold keys whose values cancelled to zero.
    pub(crate) fn keys(&self) -> impl Iterator<Item = I> + '_ {
        self.index.iter().copied()
    }

    pub(crate) fn entries(&self) -> impl Iterator<Item = (I, f64)> + '_ {
        self.index
            .iter()
            .map(|&key| (key, self.value.get(key.slot()).copied().unwrap_or(0.0)))
    }

    pub(crate) fn copy_entries_into(
        &self,
        out: &mut Vec<(I, f64)>,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "scattered::copy_entries_into",
        };
        out.clear();
        out.reserve(self.index.len());
        for &key in &self.index {
            let value = *self.value.get(key.slot()).ok_or(missing)?;
            out.push((key, value));
        }
        Ok(())
    }

    #[inline]
    fn clear_member_bitmap(&mut self) {
        if self.member_state == MemberBitmap::Populated {
            self.member.clear();
            self.member_state = MemberBitmap::Clear;
        }
    }

    #[inline]
    fn restore_member(&mut self) {
        if self.tracking == Index::Listed {
            for &key in &self.index {
                self.member.insert(Scattered::<I>::bit(key));
            }
            self.member_state = if self.index.is_empty() {
                MemberBitmap::Clear
            } else {
                MemberBitmap::Populated
            };
            self.tracking = Index::Exact;
        }
    }

    fn bit(key: I) -> u32 {
        u32::try_from(key.slot()).unwrap_or(u32::MAX)
    }
}

#[cfg(test)]
mod tests;
