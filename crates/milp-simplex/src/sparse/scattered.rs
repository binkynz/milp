//! Scattered vectors with pattern tracking.
//!
//! Members held as a bitmap; a tracked pattern is put in slot order by a pass over its members' words or via a 2-level `O(N / 4096)` summary bitset when sparse over large dimensions, an untracked one is rebuilt by a scan of the values, and `tidy_dense` keeps a bitmap-free sorted index (`Index::Listed`) below 3/4 density or switches to a branchless count-only dense scan (`Index::Lost`) via sampled dense detection, 8-slot bitmask tidying, and zero-sweep `mark_zeroed`.
//!
//! # References
//!
//! - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and how to exploit it. Computational Optimization and Applications 32(3):259-283.
//! - I. S. Duff, A. M. Erisman, J. K. Reid (1986). Direct Methods for Sparse Matrices. Oxford University Press (Clarendon Press), Oxford.

use crate::sparse::bitmap;
use crate::{index, policy, session};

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

fn visit_summary_words(
    summary: &mut [u64],
    min_s: usize,
    max_s: usize,
    mut visit: impl FnMut(usize),
) {
    if min_s > max_s {
        return;
    }
    let Some(summary_slice) = summary.get_mut(min_s..=max_s) else {
        return;
    };
    for (offset, s_slot) in summary_slice.iter_mut().enumerate() {
        let mut sm = *s_slot;
        if sm == 0 {
            continue;
        }
        *s_slot = 0;
        let s_base = (min_s + offset) << 6;
        while sm != 0 {
            let sw_bit = sm.trailing_zeros() as usize;
            sm &= sm - 1;
            visit(s_base + sw_bit);
        }
    }
}

#[inline]
fn tidy_member_word<I: index::Key>(
    values: &mut [f64],
    word: &mut u64,
    base: u32,
    index: &mut Vec<I>,
) {
    let orig = *word;
    if orig == 0 {
        return;
    }
    let mut rest = orig;
    let mut kept = orig;
    while rest != 0 {
        let bit = rest.trailing_zeros();
        rest &= rest - 1;
        match values.get_mut(bit as usize) {
            Some(entry) if entry.abs() < policy::ZERO => {
                *entry = 0.0;
                kept &= !(1_u64 << bit);
            }
            Some(_) => index.push(I::from_slot(base.saturating_add(bit))),
            None => kept &= !(1_u64 << bit),
        }
    }
    if kept != orig {
        *word = kept;
    }
}

impl<I: crate::index::Key + Ord> Scattered<I> {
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
            if member.insert(Scattered::<I>::bit(key)) {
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

    // Adds `delta` to `key` in sparse mode and returns whether `key` was newly marked.
    #[cfg(test)]
    pub(crate) fn add_marked(
        &mut self,
        key: I,
        delta: f64,
    ) -> Result<bool, session::InvariantError> {
        self.restore_member();
        let missing = session::InvariantError {
            at: "scattered::add_marked",
        };
        let value = self.value.get_mut(key.slot()).ok_or(missing)?;
        let newly_marked = self.member.insert(Scattered::<I>::bit(key));

        if newly_marked {
            self.index.push(key);
        }
        self.member_state = MemberBitmap::Populated;
        *value += delta;
        self.pattern = Pattern::Dirty;
        Ok(newly_marked)
    }

    // Sets `key` to `value` in slot order without requiring a follow-up `tidy`. Callers must
    // supply distinct keys in strictly ascending slot order on a cleared, exact-tracked vector.
    #[cfg(test)]
    pub(crate) fn push_ordered(
        &mut self,
        key: I,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        let invalid = session::InvariantError {
            at: "scattered::push_ordered",
        };
        if self.tracking != Index::Exact {
            return Err(invalid);
        }
        debug_assert!(self.index.last().is_none_or(|&prev| prev < key));
        if self.index.last().is_some_and(|&prev| prev >= key) {
            self.pattern = Pattern::Dirty;
        }
        let slot = self.value.get_mut(key.slot()).ok_or(invalid)?;
        if value.abs() < policy::ZERO {
            return Ok(());
        }
        *slot = value;
        self.member.insert(Scattered::<I>::bit(key));
        self.member_state = MemberBitmap::Populated;
        self.index.push(key);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn take(&mut self, key: I) -> Result<f64, session::InvariantError> {
        let slot = self
            .value
            .get_mut(key.slot())
            .ok_or(session::InvariantError {
                at: "scattered::take",
            })?;
        let value = *slot;

        if value.to_bits() != 0 {
            *slot = 0.0;
        }
        self.pattern = Pattern::Dirty;
        Ok(value)
    }

    #[cfg(test)]
    pub(crate) fn load(&mut self, other: &Scattered<I>) -> Result<(), session::InvariantError> {
        self.load_for_mode(other, Mode::Sparse)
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

impl<I: index::Key + Ord> Scattered<I> {
    // Puts the pattern in slot order and drops entries that cancelled. A tracked pattern is
    // ordered by a pass over its members' words when it holds enough entries a word, else by a
    // sort; an untracked one is rebuilt by a scan of the values, which finds the same keys in the
    // same order: outside the pattern every value is zero. All three keep a NaN, which compares
    // false, so that the checks downstream see it.
    pub(crate) fn tidy(&mut self) {
        if self.tracking == Index::Exact {
            let words =
                bitmap::Bitmap::words_for(u32::try_from(self.value.len()).unwrap_or(u32::MAX));
            let s_words = words.div_ceil(bitmap::Bitmap::BITS as usize);
            let k = self.index.len();
            if words <= k.saturating_mul(Self::FLAT_WORDS_PER_ENTRY) {
                let value = &mut self.value;
                let index = &mut self.index;
                index.clear();
                let mut base = 0_u32;
                for (values, word) in value
                    .chunks_mut(bitmap::Bitmap::BITS as usize)
                    .zip(self.member.words_mut())
                {
                    tidy_member_word(values, word, base, index);
                    base = base.saturating_add(bitmap::Bitmap::BITS);
                }
            } else if k > Self::MIN_HIER_ENTRIES
                && s_words <= k.saturating_mul(Self::SUMMARY_WORDS_PER_ENTRY)
            {
                if self.sort_summary.len() < s_words {
                    self.sort_summary.resize(s_words, 0);
                }
                let mut ok = true;
                let mut min_s = usize::MAX;
                let mut max_s = 0_usize;
                for &key in &self.index {
                    let w_idx = key.slot() >> 6;
                    let s_idx = w_idx >> 6;
                    let Some(s_slot) = self.sort_summary.get_mut(s_idx) else {
                        ok = false;
                        break;
                    };
                    *s_slot |= 1_u64 << (w_idx & 63);
                    min_s = min_s.min(s_idx);
                    max_s = max_s.max(s_idx);
                }
                if ok && min_s <= max_s {
                    self.index.clear();
                    let value = &mut self.value;
                    let member_words = self.member.words_mut();
                    let index = &mut self.index;
                    visit_summary_words(&mut self.sort_summary, min_s, max_s, |w_idx| {
                        let Some(word) = member_words.get_mut(w_idx) else {
                            return;
                        };
                        let base_usize = w_idx << 6;
                        if let Some(chunk) = value.get_mut(base_usize..) {
                            let base = u32::try_from(base_usize).unwrap_or(u32::MAX);
                            tidy_member_word(chunk, word, base, index);
                        } else {
                            *word = 0;
                        }
                    });
                } else {
                    visit_summary_words(&mut self.sort_summary, min_s, max_s, |_| {});
                    self.sort_and_retain_exact();
                }
            } else {
                self.sort_and_retain_exact();
            }
        } else {
            self.index.clear();

            let mut base = 0_u32;
            for (values, word) in self
                .value
                .chunks_mut(bitmap::Bitmap::BITS as usize)
                .zip(self.member.words_mut())
            {
                let mut kept = 0_u64;
                let mut sub_base = 0_u32;
                let (chunks, rem) = values.as_chunks_mut::<8>();
                let zero_bits = policy::ZERO.to_bits();
                for sub in chunks {
                    kept |= u64::from(Self::tidy_chunk8(sub, zero_bits)) << sub_base;
                    sub_base += 8;
                }
                if !rem.is_empty() {
                    kept |= u64::from(Self::tidy_subchunk_mask(rem, zero_bits)) << sub_base;
                }
                if *word != kept {
                    *word = kept;
                }
                while kept != 0 {
                    self.index
                        .push(I::from_slot(base.saturating_add(kept.trailing_zeros())));
                    kept &= kept - 1;
                }
                base = base.saturating_add(bitmap::Bitmap::BITS);
            }
            self.member_state = if self.index.is_empty() {
                MemberBitmap::Clear
            } else {
                MemberBitmap::Populated
            };
            self.dense_count = 0;
            self.tracking = Index::Exact;
        }
        self.pattern = Pattern::Tidy;
    }

    pub(crate) fn promote_listed_to_exact(&mut self) {
        self.restore_member();
        self.tracking = Index::Exact;
    }

    fn sort_and_retain_exact(&mut self) {
        self.index.sort_unstable();
        let value = &mut self.value;
        let member = &mut self.member;
        self.index.retain(|key| match value.get_mut(key.slot()) {
            Some(entry) if entry.abs() < policy::ZERO => {
                *entry = 0.0;
                member.remove(Self::bit(*key));
                false
            }
            Some(_) => true,
            None => false,
        });
    }

    // Sorts an `Index::Listed` vector whose keys are already unique and above tolerance (with all
    // other slots zero), switching to a 2-level summary bitset scatter-drain when sparse over
    // large vectors and to a linear chunk scan when dense enough to beat `O(k log k)`.
    pub(crate) fn sort_listed(&mut self) {
        if self.index.len().saturating_mul(4) >= self.value.len() {
            self.rebuild_listed_from_tidy_dense();
            return;
        }
        let k = self.index.len();
        let s_words = self.member.words().div_ceil(bitmap::Bitmap::BITS as usize);
        if k > Self::MIN_HIER_ENTRIES
            && self.member_state == MemberBitmap::Clear
            && s_words <= k.saturating_mul(Self::SUMMARY_WORDS_PER_ENTRY)
        {
            if self.sort_summary.len() < s_words {
                self.sort_summary.resize(s_words, 0);
            }
            let mut ok = true;
            let mut min_s = usize::MAX;
            let mut max_s = 0_usize;
            {
                let words = self.member.words_mut();
                for &key in &self.index {
                    let slot = key.slot();
                    let w_idx = slot >> 6;
                    let s_idx = w_idx >> 6;
                    let (Some(w_slot), Some(s_slot)) =
                        (words.get_mut(w_idx), self.sort_summary.get_mut(s_idx))
                    else {
                        ok = false;
                        break;
                    };
                    let bit = 1_u64 << (slot & 63);
                    if *w_slot & bit != 0 {
                        ok = false;
                        break;
                    }
                    *w_slot |= bit;
                    *s_slot |= 1_u64 << (w_idx & 63);
                    min_s = min_s.min(s_idx);
                    max_s = max_s.max(s_idx);
                }
                if ok && min_s <= max_s {
                    self.index.clear();
                    let index = &mut self.index;
                    visit_summary_words(&mut self.sort_summary, min_s, max_s, |w_idx| {
                        let Some(w_slot) = words.get_mut(w_idx) else {
                            return;
                        };
                        let mut bits = *w_slot;
                        *w_slot = 0;
                        let base = u32::try_from(w_idx)
                            .unwrap_or(u32::MAX)
                            .saturating_mul(bitmap::Bitmap::BITS);
                        while bits != 0 {
                            index.push(I::from_slot(base.saturating_add(bits.trailing_zeros())));
                            bits &= bits - 1;
                        }
                    });
                } else {
                    visit_summary_words(&mut self.sort_summary, min_s, max_s, |w_idx| {
                        if let Some(w_slot) = words.get_mut(w_idx) {
                            *w_slot = 0;
                        }
                    });
                    self.index.sort_unstable();
                }
            }
        } else {
            self.index.sort_unstable();
        }
        self.dense_count = 0;
        self.tracking = Index::Listed;
        self.pattern = Pattern::Tidy;
    }

    // Rebuilds a sorted `Index::Listed` key list from a dense vector whose entries are already
    // zeroed below tolerance (so every nonzero bit pattern is kept), without populating `member`.
    pub(crate) fn rebuild_listed_from_tidy_dense(&mut self) {
        self.clear_member_bitmap();
        self.index.clear();
        let mut base = 0_u32;
        let (chunks, rem) = self.value.as_chunks::<8>();
        for sub in chunks {
            let mut mask = 0_u8;
            for (offset, &value) in (0_u32..).zip(sub) {
                mask |= u8::from(value.to_bits() != 0) << offset;
            }
            if mask == 0xFF {
                self.index.extend_from_slice(&[
                    I::from_slot(base),
                    I::from_slot(base.saturating_add(1)),
                    I::from_slot(base.saturating_add(2)),
                    I::from_slot(base.saturating_add(3)),
                    I::from_slot(base.saturating_add(4)),
                    I::from_slot(base.saturating_add(5)),
                    I::from_slot(base.saturating_add(6)),
                    I::from_slot(base.saturating_add(7)),
                ]);
            } else {
                while mask != 0 {
                    self.index
                        .push(I::from_slot(base.saturating_add(mask.trailing_zeros())));
                    mask &= mask - 1;
                }
            }
            base = base.saturating_add(8);
        }
        for (offset, &value) in (0_u32..).zip(rem) {
            if value.to_bits() != 0 {
                self.index.push(I::from_slot(base.saturating_add(offset)));
            }
        }
        self.dense_count = 0;
        self.tracking = Index::Listed;
        self.pattern = Pattern::Tidy;
    }

    // Tidies a dense-written vector in place and records every kept key in ascending slot order
    // (`Index::Listed`) without populating `member`, for solve outputs that are only read.
    pub(crate) fn tidy_listed_from_dense(&mut self) {
        if self.tracking == Index::Exact {
            self.tidy();
            return;
        }
        self.clear_member_bitmap();
        let zero_bits = policy::ZERO.to_bits();
        self.index.clear();
        if self.value.len() <= 32_768 {
            self.index.reserve(self.value.len() / 2);
        }
        let mut base = 0_u32;
        let (chunks, rem) = self.value.as_chunks_mut::<8>();
        for sub in chunks {
            let mut kept = Self::tidy_chunk8(sub, zero_bits);
            if kept == 0xFF {
                self.index.extend_from_slice(&[
                    I::from_slot(base),
                    I::from_slot(base.saturating_add(1)),
                    I::from_slot(base.saturating_add(2)),
                    I::from_slot(base.saturating_add(3)),
                    I::from_slot(base.saturating_add(4)),
                    I::from_slot(base.saturating_add(5)),
                    I::from_slot(base.saturating_add(6)),
                    I::from_slot(base.saturating_add(7)),
                ]);
            } else {
                while kept != 0 {
                    self.index
                        .push(I::from_slot(base.saturating_add(kept.trailing_zeros())));
                    kept &= kept - 1;
                }
            }
            base = base.saturating_add(8);
        }
        if !rem.is_empty() {
            let mut kept = Self::tidy_subchunk_mask(rem, zero_bits);
            while kept != 0 {
                self.index
                    .push(I::from_slot(base.saturating_add(kept.trailing_zeros())));
                kept &= kept - 1;
            }
        }
        self.dense_count = 0;
        self.tracking = Index::Listed;
        self.pattern = Pattern::Tidy;
    }

    // Drops sub-tolerance entries from a dense-written vector without populating `member`. While
    // the kept count stays below 3/4 of the vector length, records the sorted sparse index
    // (`Index::Listed`) so downstream scans touch only nonzeros; once denser, switches to a
    // branchless count-only loop (`Index::Lost`) to avoid writing a huge index vector.
    pub(crate) fn tidy_dense(&mut self) {
        if self.tracking == Index::Exact {
            self.tidy();
            return;
        }
        self.clear_member_bitmap();
        let zero_bits = policy::ZERO.to_bits();
        let index_limit = self.value.len().saturating_mul(3) / 4;
        self.index.clear();
        let mut count = 0_usize;
        let mut indexing = !Self::sample_dense(&self.value, zero_bits);
        let mut base = 0_u32;
        let (chunks, rem) = self.value.as_chunks_mut::<8>();
        if indexing {
            let mut iter = chunks.iter_mut();
            for sub in iter.by_ref() {
                let kept = Self::tidy_chunk8(sub, zero_bits);
                if kept != 0 {
                    count += kept.count_ones() as usize;
                    if !Self::push_mask(&mut self.index, base, kept, count, index_limit) {
                        indexing = false;
                        break;
                    }
                }
                base = base.saturating_add(8);
            }
            if !indexing {
                for sub in iter {
                    count += Self::tidy_chunk8(sub, zero_bits).count_ones() as usize;
                }
            }
        } else {
            for sub in chunks {
                count += Self::tidy_chunk8(sub, zero_bits).count_ones() as usize;
            }
        }
        if !rem.is_empty() {
            let kept = Self::tidy_subchunk_mask(rem, zero_bits);
            if kept != 0 {
                count += kept.count_ones() as usize;
                if indexing {
                    indexing = Self::push_mask(&mut self.index, base, kept, count, index_limit);
                }
            }
        }
        if indexing {
            self.dense_count = 0;
            self.tracking = Index::Listed;
        } else if count.saturating_mul(4) < self.value.len() {
            // Post-cancellation sparsity is below 1/4 even when sampling saw dense entries;
            // recover `Index::Listed` so downstream CHUZC and dual updates remain O(nnz).
            self.rebuild_listed_from_tidy_dense();
            return;
        } else {
            self.dense_count = count;
            self.tracking = Index::Lost;
        }
        self.pattern = Pattern::Tidy;
    }

    // Whether a large dense vector samples at least `min_hits` out of 512 above tolerance.
    #[inline]
    pub(crate) fn samples_at_least(&self, zero_bits: u64, min_hits: usize) -> bool {
        Self::sample_dense_min(&self.value, zero_bits, min_hits)
    }

    // Prepares an untidy dense vector for a dense-only fused tidy-and-scan pass.
    pub(crate) fn begin_dense_only_tidy(&mut self) -> &mut [f64] {
        self.clear_member_bitmap();
        self.index.clear();
        &mut self.value
    }

    // Completes a dense-only tidy pass whose nonzero entries are already in `self.value`.
    pub(crate) fn finish_dense_only_tidy(&mut self, count: usize) {
        self.dense_count = count;
        self.tracking = Index::Lost;
        self.pattern = Pattern::Tidy;
    }

    // Zeroes sub-tolerance entries in `self.value` and pushes kept `(key, value)` pairs in
    // ascending slot order into `out` without touching `self.member` or `self.index`.
    pub(crate) fn extract_tidy_entries_into(&mut self, out: &mut Vec<(I, f64)>) {
        let zero_bits = policy::ZERO.to_bits();
        out.clear();
        let mut base = 0_u32;
        let (chunks, rem) = self.value.as_chunks_mut::<8>();
        for sub in chunks {
            let mut kept = Self::tidy_chunk8(sub, zero_bits);
            while kept != 0 {
                let offset = kept.trailing_zeros();
                kept &= kept - 1;
                if let Some(&val) = sub.get(offset as usize) {
                    out.push((I::from_slot(base.saturating_add(offset)), val));
                }
            }
            base = base.saturating_add(8);
        }
        if !rem.is_empty() {
            let mut kept = Self::tidy_subchunk_mask(rem, zero_bits);
            while kept != 0 {
                let offset = kept.trailing_zeros();
                kept &= kept - 1;
                if let Some(&val) = rem.get(offset as usize) {
                    out.push((I::from_slot(base.saturating_add(offset)), val));
                }
            }
        }
    }

    #[inline]
    fn push_mask(index: &mut Vec<I>, base: u32, mut kept: u8, count: usize, limit: usize) -> bool {
        if count >= limit {
            index.clear();
            return false;
        }
        if kept == 0xFF {
            index.extend_from_slice(&[
                I::from_slot(base),
                I::from_slot(base.saturating_add(1)),
                I::from_slot(base.saturating_add(2)),
                I::from_slot(base.saturating_add(3)),
                I::from_slot(base.saturating_add(4)),
                I::from_slot(base.saturating_add(5)),
                I::from_slot(base.saturating_add(6)),
                I::from_slot(base.saturating_add(7)),
            ]);
            return true;
        }
        while kept != 0 {
            index.push(I::from_slot(base.saturating_add(kept.trailing_zeros())));
            kept &= kept - 1;
        }
        true
    }

    // Estimates whether at least 3/4 of a large vector is above tolerance so `tidy_dense` can skip
    // building and discarding a large sparse index.
    #[inline]
    fn sample_dense(values: &[f64], zero_bits: u64) -> bool {
        Self::sample_dense_min(values, zero_bits, 384)
    }

    fn sample_dense_min(values: &[f64], zero_bits: u64, min_hits: usize) -> bool {
        if values.len() < 4096 {
            return false;
        }
        let step = values.len() / 512;
        let mut hits = 0_usize;
        let mut at = 0_usize;
        while let Some(&v) = values.get(at) {
            hits += usize::from((v.to_bits() & 0x7fff_ffff_ffff_ffff) >= zero_bits);
            at = at.saturating_add(step);
        }
        hits >= min_hits
    }

    #[inline]
    pub(crate) fn tidy_chunk8(sub: &mut [f64; 8], zero_bits: u64) -> u8 {
        Self::tidy_subchunk_mask(sub, zero_bits)
    }

    #[inline]
    pub(crate) fn tidy_subchunk_mask(sub: &mut [f64], zero_bits: u64) -> u8 {
        let any = sub.iter().fold(0_u64, |acc, v| acc | v.to_bits());
        if any == 0 {
            return 0;
        }
        let mut kept = 0_u8;
        let mut clear = 0_u8;
        for (offset, &value) in sub.iter().enumerate() {
            let bits = value.to_bits();
            let keep = u8::from((bits & 0x7fff_ffff_ffff_ffff) >= zero_bits);
            let nonzero = u8::from(bits != 0);
            kept |= keep << offset;
            clear |= (nonzero ^ keep) << offset;
        }
        while clear != 0 {
            let offset = clear.trailing_zeros() as usize;
            clear &= clear - 1;
            if let Some(entry) = sub.get_mut(offset) {
                *entry = 0.0;
            }
        }
        kept
    }
}

#[cfg(test)]
mod tests {
    use crate::index::Key as _;
    use crate::slot;
    use crate::sparse::scattered;

    #[test]
    fn cancelled_key_is_indexed_once() {
        let key = slot::Row::from_slot(1);
        let mut source = scattered::Scattered::new(3);
        source.add(key, 1.0, scattered::Mode::Sparse).unwrap();
        source.add(key, -1.0, scattered::Mode::Sparse).unwrap();
        source.add(key, 2.0, scattered::Mode::Sparse).unwrap();
        assert_eq!(source.entries().collect::<Vec<_>>(), vec![(key, 2.0)]);

        let mut copy = scattered::Scattered::new(3);
        copy.load(&source).unwrap();
        assert_eq!(copy.value(key), Some(2.0));
        assert_eq!(copy.count(), 1);
    }

    #[test]
    fn taken_key_is_indexed_once() {
        let key = slot::Row::from_slot(0);
        let mut source = scattered::Scattered::new(2);
        source.add(key, 3.0, scattered::Mode::Sparse).unwrap();
        assert_eq!(source.take(key).unwrap(), 3.0);
        source.add(key, 4.0, scattered::Mode::Sparse).unwrap();
        assert_eq!(source.count(), 1);

        let mut copy = scattered::Scattered::new(2);
        copy.load(&source).unwrap();
        assert_eq!(copy.value(key), Some(4.0));
    }

    #[test]
    fn tidy_forgets_cancelled_keys() {
        let key = slot::Row::from_slot(2);
        let mut vector = scattered::Scattered::new(3);
        vector.add(key, 1.0, scattered::Mode::Sparse).unwrap();
        vector.add(key, -1.0, scattered::Mode::Sparse).unwrap();
        vector.tidy();
        assert_eq!(vector.count(), 0);

        vector.add(key, 5.0, scattered::Mode::Sparse).unwrap();
        assert_eq!(vector.entries().collect::<Vec<_>>(), vec![(key, 5.0)]);
    }

    // A pattern dense enough to be rebuilt by a scan of the values gives the keys a sort of the
    // pattern gives, in the same order, without the ones that cancelled.
    #[test]
    fn a_dense_pattern_tidies_to_what_the_sorted_pattern_gives() {
        let slots = [7_u32, 3, 9, 0, 12, 5, 1, 15, 4, 11];
        let mut dense = scattered::Scattered::new(16);
        let mut sparse = scattered::Scattered::new(400);
        for (&slot, value) in slots.iter().zip(1..) {
            let value = f64::from(value);
            dense
                .add(slot::Row::from_slot(slot), value, scattered::Mode::Sparse)
                .unwrap();
            sparse
                .add(slot::Row::from_slot(slot), value, scattered::Mode::Sparse)
                .unwrap();
        }
        for vector in [&mut dense, &mut sparse] {
            vector
                .add(slot::Row::from_slot(9), -3.0, scattered::Mode::Sparse)
                .unwrap();
            vector.tidy();
        }

        let keys = |vector: &scattered::Scattered<slot::Row>| vector.entries().collect::<Vec<_>>();
        assert_eq!(keys(&dense), keys(&sparse));
        assert_eq!(dense.count(), slots.len() - 1);
        assert!(
            keys(&dense)
                .iter()
                .zip(keys(&dense).iter().skip(1))
                .all(|(before, after)| before.0 < after.0)
        );
    }

    // A NaN is kept as a member whichever way the pattern is tidied, so the checks that read the
    // result see it.
    #[test]
    fn a_nan_survives_tidying_dense_or_sparse() {
        let nan = slot::Row::from_slot(3);
        let mut dense = scattered::Scattered::new(4);
        let mut sparse = scattered::Scattered::new(400);
        for vector in [&mut dense, &mut sparse] {
            vector
                .add(slot::Row::from_slot(1), 1.0, scattered::Mode::Sparse)
                .unwrap();
            vector.add(nan, f64::NAN, scattered::Mode::Sparse).unwrap();
            vector.tidy();
        }

        for vector in [&dense, &sparse] {
            assert_eq!(vector.count(), 2);
            assert!(vector.value(nan).unwrap().is_nan());
        }
    }

    // A dense scan over many words of slots, the last one partially filled, keeps what a sorted pattern
    // keeps in the same order, with a NaN and without the values that cancelled or fell under the
    // zero tolerance, and leaves the dropped slots zero and outside the pattern.
    #[test]
    fn a_dense_scan_over_many_words_keeps_what_the_sorted_pattern_keeps() {
        let size = 203_u32;
        let value = |slot: u32| match slot % 11 {
            0 => 1e-16,
            1 => -0.0,
            2 if slot.is_multiple_of(3) => f64::NAN,
            3 => -f64::from(slot),
            _ => f64::from(slot) + 0.5,
        };
        let slots: Vec<u32> = (0..size).rev().filter(|slot| slot % 7 != 4).collect();
        let mut dense = scattered::Scattered::new(size);
        let mut sparse = scattered::Scattered::new(size * 64);
        let mut lost = scattered::Scattered::new(size);
        for &slot in &slots {
            let key = slot::Row::from_slot(slot);
            dense
                .add(key, value(slot), scattered::Mode::Sparse)
                .unwrap();
            sparse
                .add(key, value(slot), scattered::Mode::Sparse)
                .unwrap();
            lost.add(key, value(slot), scattered::Mode::Dense).unwrap();
        }
        for vector in [&mut dense, &mut sparse, &mut lost] {
            vector.tidy();
        }

        let bits = |vector: &scattered::Scattered<slot::Row>| {
            vector
                .entries()
                .map(|(key, value)| (key, value.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&dense), bits(&sparse));
        assert_eq!(bits(&lost), bits(&sparse));
        let kept: Vec<u32> = (0..size)
            .filter(|slot| {
                slots.contains(slot) && (value(*slot).abs() >= 1e-14 || value(*slot).is_nan())
            })
            .collect();
        assert_eq!(
            dense
                .keys()
                .map(|key| key.slot() as u32)
                .collect::<Vec<_>>(),
            kept
        );
        for slot in 0..size {
            let key = slot::Row::from_slot(slot);
            if !kept.contains(&slot) {
                assert_eq!(dense.value(key).unwrap().to_bits(), 0.0_f64.to_bits());
                assert_eq!(lost.value(key).unwrap().to_bits(), 0.0_f64.to_bits());
            }
        }
        dense
            .add(slot::Row::from_slot(1), 2.0, scattered::Mode::Sparse)
            .unwrap();
        assert_eq!(dense.count(), kept.len() + 1);
    }

    // A tracked pattern ordered by a pass over its members' words, one ordered by a sort (the same
    // slots among many more) and an untracked one rebuilt by a scan keep the same entries in the
    // same order, and afterwards each holds as members exactly the slots it kept.
    #[test]
    fn the_members_pass_the_sort_and_the_scan_tidy_alike() {
        let size = 203_u32;
        let value = |slot: u32| match slot % 5 {
            0 => 1e-15,
            1 => -0.0,
            _ => f64::from(slot) - 100.5,
        };
        let slots: Vec<u32> = (0..size).rev().filter(|slot| slot % 3 != 1).collect();
        let mut walked = scattered::Scattered::new(size);
        let mut sorted = scattered::Scattered::new(size * 512);
        let mut scanned = scattered::Scattered::new(size);
        for &slot in &slots {
            let key = slot::Row::from_slot(slot);
            walked
                .add(key, value(slot), scattered::Mode::Sparse)
                .unwrap();
            sorted
                .add(key, value(slot), scattered::Mode::Sparse)
                .unwrap();
            scanned
                .add(key, value(slot), scattered::Mode::Dense)
                .unwrap();
        }
        for vector in [&mut walked, &mut sorted, &mut scanned] {
            vector.tidy();
        }

        let bits = |vector: &scattered::Scattered<slot::Row>| {
            vector
                .entries()
                .map(|(key, value)| (key, value.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&walked), bits(&sorted));
        assert_eq!(bits(&scanned), bits(&sorted));
        for vector in [&mut walked, &mut sorted, &mut scanned] {
            let before = vector.count();
            for slot in 0..size {
                vector
                    .add(slot::Row::from_slot(slot), 0.0, scattered::Mode::Sparse)
                    .unwrap();
            }
            assert_eq!(vector.count(), size as usize);
            assert!(before < vector.count());
            vector.tidy();
            assert_eq!(vector.count(), before);
        }
    }

    #[test]
    fn add_marked_reports_only_first_insertion_and_accumulates_deltas() {
        let key = slot::Row::from_slot(2);
        let other = slot::Row::from_slot(5);
        let mut vector = scattered::Scattered::new(8);

        assert!(vector.add_marked(key, 1.5).unwrap());
        assert!(!vector.add_marked(key, 2.5).unwrap());
        assert!(vector.add_marked(other, -3.0).unwrap());
        assert!(!vector.add_marked(other, 0.0).unwrap());
        assert_eq!(vector.count(), 2);
        assert_eq!(vector.value(key), Some(4.0));
        assert_eq!(vector.value(other), Some(-3.0));

        vector.clear();
        assert!(vector.add_marked(key, 1.0).unwrap());
    }

    #[test]
    fn push_ordered_matches_add_and_tidy_across_zeros_and_nans() {
        let entries = [
            (0_u32, 3.5),
            (2, 0.0),
            (5, 1e-16),
            (7, -0.0),
            (63, f64::NAN),
            (64, -4.25),
            (129, 1e-14),
        ];
        let mut ordered = scattered::Scattered::new(140);
        let mut via_add = scattered::Scattered::new(140);

        for &(slot, value) in &entries {
            let key = slot::Row::from_slot(slot);
            ordered.push_ordered(key, value).unwrap();
            via_add.add(key, value, scattered::Mode::Sparse).unwrap();
        }
        via_add.tidy();

        let to_bits = |vec: &scattered::Scattered<slot::Row>| {
            vec.entries()
                .map(|(k, v)| (k, v.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(to_bits(&ordered), to_bits(&via_add));
        assert_eq!(ordered.count(), 4);

        ordered.clear();
        assert_eq!(ordered.count(), 0);
        for &(slot, _) in &entries {
            let key = slot::Row::from_slot(slot);
            assert_eq!(ordered.value(key), Some(0.0));
            ordered.push_ordered(key, 1.0).unwrap();
        }
        assert_eq!(ordered.count(), entries.len());
    }

    #[test]
    fn dense_tracked_tidy_matches_sparse_on_partial_cancellations_and_nans() {
        let mut dense = scattered::Scattered::new(130);
        let mut sparse = scattered::Scattered::new(10_000);
        let ops = [
            (3_u32, 1.0),
            (10, 2.5),
            (63, -3.0),
            (64, 4.0),
            (65, f64::NAN),
            (128, 1e-15),
            (3, -1.0),
            (70, 5.0),
            (80, 6.0),
            (90, 7.0),
            (100, 8.0),
            (110, 9.0),
            (120, 10.0),
        ];
        for &(slot, value) in &ops {
            let key = slot::Row::from_slot(slot);
            dense.add(key, value, scattered::Mode::Sparse).unwrap();
            sparse.add(key, value, scattered::Mode::Sparse).unwrap();
        }
        dense.tidy();
        sparse.tidy();

        let to_bits = |vec: &scattered::Scattered<slot::Row>| {
            vec.entries()
                .map(|(k, v)| (k, v.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(to_bits(&dense), to_bits(&sparse));
        dense.clear();
        for slot in 0..130_u32 {
            assert_eq!(dense.value(slot::Row::from_slot(slot)), Some(0.0));
        }
    }

    #[test]
    fn lost_tidy_skips_zero_chunks_clears_stale_bits_and_tracks_pattern() {
        let size = 260_u32;
        let mut lost = scattered::Scattered::new(size);
        let mut exact = scattered::Scattered::new(size * 64);
        assert_eq!(lost.pattern(), scattered::Pattern::Tidy);

        // Populate chunk 0 and chunk 2, leaving chunk 1 and chunk 3 all +0.0.
        // Mark a stale bit in chunk 1 via add_sparse + take before switching to Lost.
        let stale = slot::Row::from_slot(70);
        lost.add(stale, 3.0, scattered::Mode::Sparse).unwrap();
        assert_eq!(lost.pattern(), scattered::Pattern::Dirty);
        assert_eq!(lost.take(stale).unwrap(), 3.0);
        assert_eq!(lost.pattern(), scattered::Pattern::Dirty);

        let entries = [
            (0_u32, -0.0),
            (3, 1e-15),
            (5, 2.5),
            (63, f64::NAN),
            (130, -4.0),
            (135, -0.0),
            (191, 1e-16),
        ];
        for &(slot, value) in &entries {
            let key = slot::Row::from_slot(slot);
            lost.add(key, value, scattered::Mode::Dense).unwrap();
            exact.add(key, value, scattered::Mode::Sparse).unwrap();
        }
        assert_eq!(lost.tracking(), scattered::Index::Lost);
        assert_eq!(lost.pattern(), scattered::Pattern::Dirty);

        lost.tidy();
        exact.tidy();
        assert_eq!(lost.tracking(), scattered::Index::Exact);
        assert_eq!(lost.pattern(), scattered::Pattern::Tidy);

        let to_bits = |vec: &scattered::Scattered<slot::Row>| {
            vec.entries()
                .map(|(k, v)| (k, v.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(to_bits(&lost), to_bits(&exact));
        for slot in [0_u32, 3, 70, 135, 191] {
            assert_eq!(
                lost.value(slot::Row::from_slot(slot)).unwrap().to_bits(),
                0.0_f64.to_bits()
            );
        }

        // Re-adding into a tidied vector marks it dirty again; clear and push_ordered stay tidy.
        let _ = lost.values_mut();
        assert_eq!(lost.pattern(), scattered::Pattern::Dirty);
        lost.clear();
        assert_eq!(lost.pattern(), scattered::Pattern::Tidy);
        lost.push_ordered(slot::Row::from_slot(2), 1.5).unwrap();
        lost.push_ordered(slot::Row::from_slot(4), 1e-16).unwrap();
        assert_eq!(lost.pattern(), scattered::Pattern::Tidy);
    }

    #[test]
    fn add_scaled_slice_matches_add_sparse_bit_for_bit() {
        let keys = [
            slot::Row::from_slot(1),
            slot::Row::from_slot(63),
            slot::Row::from_slot(1),
            slot::Row::from_slot(7),
            slot::Row::from_slot(129),
        ];
        let values = [2.25, -0.0, -2.25, 1.375, 0.5];
        let scales = [0.0, -0.0, 3.125, -0.125];

        for &scale in &scales {
            let mut batched = scattered::Scattered::new(140);
            let mut scalar = scattered::Scattered::new(140);
            batched.add_scaled_slice(&keys, &values, -scale).unwrap();
            for (&key, &value) in keys.iter().zip(&values) {
                scalar.add_sparse(key, -value * scale).unwrap();
            }
            assert_eq!(batched.pattern(), scattered::Pattern::Dirty);
            assert_eq!(batched.keys_slice(), scalar.keys_slice());
            assert_eq!(
                batched
                    .values()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                scalar
                    .values()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            batched.tidy();
            scalar.tidy();
            assert_eq!(
                batched
                    .entries()
                    .map(|(k, v)| (k, v.to_bits()))
                    .collect::<Vec<_>>(),
                scalar
                    .entries()
                    .map(|(k, v)| (k, v.to_bits()))
                    .collect::<Vec<_>>()
            );
        }

        let mut bad = scattered::Scattered::new(10);
        assert!(bad.add_scaled_slice(&keys[..2], &values[..1], 1.0).is_err());
        assert!(bad.add_scaled_slice(&keys, &values, 1.0).is_err());
    }

    #[test]
    fn lost_tidy_eight_slot_subchunks_match_sparse_across_boundaries_and_tails() {
        let size = 133_u32;
        let mut lost = scattered::Scattered::new(size);
        let mut exact = scattered::Scattered::new(size * 64);

        // Exercise 8-slot sub-chunk boundaries (7, 8, 63, 64, 71, 72) and partial tail (< 8 slots),
        // leaving adjacent 8-slot sub-chunks untouched +0.0.
        let entries = [
            (0_u32, -0.0),
            (7, 4.5),
            (8, 1e-15),
            (63, f64::NAN),
            (64, -2.0),
            (71, -0.0),
            (72, 3.25),
            (128, 1e-16),
            (131, -7.5),
        ];
        for &(slot, value) in &entries {
            let key = slot::Row::from_slot(slot);
            lost.add(key, value, scattered::Mode::Dense).unwrap();
            exact.add(key, value, scattered::Mode::Sparse).unwrap();
        }
        lost.tidy();
        exact.tidy();

        let to_bits = |vec: &scattered::Scattered<slot::Row>| {
            vec.entries()
                .map(|(k, v)| (k, v.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(to_bits(&lost), to_bits(&exact));
        for slot in 0..size {
            if !exact.keys_slice().contains(&slot::Row::from_slot(slot)) {
                assert_eq!(
                    lost.value(slot::Row::from_slot(slot)).unwrap().to_bits(),
                    0.0_f64.to_bits()
                );
            }
        }
    }

    #[test]
    fn copy_entries_into_matches_entries_and_replaces_prior_buffer() {
        let mut vec = scattered::Scattered::new(16);
        vec.add(slot::Row::from_slot(9), -3.5, scattered::Mode::Sparse)
            .unwrap();
        vec.add(slot::Row::from_slot(2), 1.25, scattered::Mode::Sparse)
            .unwrap();
        vec.add(slot::Row::from_slot(5), f64::NAN, scattered::Mode::Sparse)
            .unwrap();
        vec.tidy();

        let mut out = vec![(slot::Row::from_slot(15), 99.0)];
        vec.copy_entries_into(&mut out).unwrap();

        let expected: Vec<_> = vec.entries().map(|(k, v)| (k, v.to_bits())).collect();
        let actual: Vec<_> = out.iter().map(|&(k, v)| (k, v.to_bits())).collect();
        assert_eq!(actual, expected);

        vec.clear();
        vec.copy_entries_into(&mut out).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn tidy_dense_matches_tidy_across_listed_lost_and_nan() {
        for (size, stride) in [(137_u32, 4_u32), (137_u32, 1_u32), (4105_u32, 1_u32)] {
            let mut dense = scattered::Scattered::new(size);
            let mut reference = scattered::Scattered::new(size);
            for slot in 0..size {
                let key = slot::Row::from_slot(slot);
                let value = if slot % stride != 0 {
                    0.0
                } else {
                    match slot % 19 {
                        0 => 0.0,
                        1 => -0.0,
                        2 => 1e-16,
                        3 => -1e-16,
                        4 => f64::NAN,
                        5 => 1.5,
                        _ => -2.25 + f64::from(slot % 7),
                    }
                };
                if value.to_bits() != 0 {
                    dense.add(key, value, scattered::Mode::Dense).unwrap();
                    reference.add(key, value, scattered::Mode::Dense).unwrap();
                }
            }
            dense.tidy_dense();
            reference.tidy();

            assert_eq!(dense.count(), reference.count());
            assert_eq!(dense.pattern(), scattered::Pattern::Tidy);
            if stride == 4 {
                assert_eq!(dense.tracking(), scattered::Index::Listed);
                assert_eq!(dense.keys_slice(), reference.keys_slice());
            } else {
                assert_eq!(dense.tracking(), scattered::Index::Lost);
                assert!(dense.is_dense_tidy());
            }
            for slot in 0..size {
                let key = slot::Row::from_slot(slot);
                assert_eq!(
                    dense.value(key).unwrap().to_bits(),
                    reference.value(key).unwrap().to_bits(),
                    "size={size} stride={stride} slot={slot}"
                );
            }

            dense.clear();
            assert_eq!(dense.count(), 0);
            assert_eq!(dense.tracking(), scattered::Index::Exact);
            assert!(dense.values().iter().all(|v| v.to_bits() == 0));
        }
    }

    #[test]
    fn tidy_dense_clears_prior_sparse_members_before_listed_and_clear() {
        let mut vec = scattered::Scattered::new(128);
        let dropped = slot::Row::from_slot(11);
        let kept = slot::Row::from_slot(25);
        vec.add_sparse(dropped, 1.0).unwrap();
        vec.add_sparse(kept, 2.0).unwrap();

        // Cancel `dropped` via dense write, then `tidy_dense` into `Index::Listed`.
        vec.add(dropped, -1.0, scattered::Mode::Dense).unwrap();
        vec.tidy_dense();
        assert_eq!(vec.tracking(), scattered::Index::Listed);
        assert_eq!(vec.keys_slice(), &[kept]);

        // Clearing must leave no stale bitmap bits for `dropped`, so a later sparse write indexes it.
        vec.clear();
        vec.add_sparse(dropped, 3.5).unwrap();
        assert_eq!(vec.count(), 1);
        assert_eq!(vec.entries().collect::<Vec<_>>(), vec![(dropped, 3.5)]);
    }

    #[test]
    fn sparse_mutators_after_listed_tidy_dense_avoid_duplicate_keys() {
        let k0 = slot::Row::from_slot(4);
        let k1 = slot::Row::from_slot(19);
        let k2 = slot::Row::from_slot(40);
        let make_listed = || {
            let mut vec = scattered::Scattered::new(128);
            vec.add(k0, 1.5, scattered::Mode::Dense).unwrap();
            vec.add(k1, -2.5, scattered::Mode::Dense).unwrap();
            vec.tidy_dense();
            assert_eq!(vec.tracking(), scattered::Index::Listed);
            vec
        };

        let mut via_sparse = make_listed();
        via_sparse.add_sparse(k0, 0.5).unwrap();
        via_sparse.add_sparse(k2, 3.0).unwrap();
        assert_eq!(via_sparse.tracking(), scattered::Index::Exact);
        assert_eq!(via_sparse.count(), 3);
        via_sparse.tidy();
        assert_eq!(
            via_sparse.entries().collect::<Vec<_>>(),
            vec![(k0, 2.0), (k1, -2.5), (k2, 3.0)]
        );

        let mut via_marked = make_listed();
        assert!(!via_marked.add_marked(k1, 1.0).unwrap());
        assert!(via_marked.add_marked(k2, 4.0).unwrap());
        assert_eq!(via_marked.count(), 3);
        assert_eq!(via_marked.value(k1), Some(-1.5));

        let mut via_scaled = make_listed();
        via_scaled
            .add_scaled_slice(&[k0, k2], &[2.0, -1.0], 0.5)
            .unwrap();
        assert_eq!(via_scaled.count(), 3);
        assert_eq!(via_scaled.value(k0), Some(2.5));
        assert_eq!(via_scaled.value(k2), Some(-0.5));

        let mut via_parts = make_listed();
        let (values, member, index) = via_parts.sparse_parts_mut();
        assert!(!member.insert(4));
        assert!(member.insert(40));
        index.push(k2);
        *values.get_mut(40).unwrap() += 7.0;
        assert_eq!(via_parts.count(), 3);
        assert_eq!(via_parts.value(k2), Some(7.0));
    }

    #[test]
    fn load_for_mode_and_mark_zeroed_preserve_values_and_state() {
        let mut source = scattered::Scattered::new(40);
        for (slot, val) in [(3_u32, 1.5), (17, -2.25), (39, 4.0)] {
            source
                .add(slot::Row::from_slot(slot), val, scattered::Mode::Sparse)
                .unwrap();
        }

        let mut sparse = scattered::Scattered::new(40);
        sparse
            .load_for_mode(&source, scattered::Mode::Sparse)
            .unwrap();
        assert_eq!(sparse.tracking(), scattered::Index::Exact);
        assert_eq!(sparse.count(), 3);
        assert_eq!(sparse.value(slot::Row::from_slot(17)), Some(-2.25));

        let mut dense = scattered::Scattered::new(40);
        dense
            .load_for_mode(&source, scattered::Mode::Dense)
            .unwrap();
        assert_eq!(dense.tracking(), scattered::Index::Lost);
        assert_eq!(dense.value(slot::Row::from_slot(3)), Some(1.5));
        assert_eq!(dense.value(slot::Row::from_slot(39)), Some(4.0));

        // Manually zero values (mirroring an exhaustive dense U sweep) and mark zeroed.
        dense.values_mut().fill(0.0);
        dense.mark_zeroed();
        assert_eq!(dense.tracking(), scattered::Index::Exact);
        assert_eq!(dense.pattern(), scattered::Pattern::Tidy);
        assert_eq!(dense.count(), 0);
        dense.add_sparse(slot::Row::from_slot(5), 9.0).unwrap();
        assert_eq!(
            dense.entries().collect::<Vec<_>>(),
            vec![(slot::Row::from_slot(5), 9.0)]
        );
    }

    #[test]
    fn listed_rebuilds_and_sort_listed_handle_full_chunks_tails_and_dense_fallback() {
        // All-8 nonzero chunk (0xFF mask) plus tail remainder, sparse enough to stay Listed.
        let mut vec = scattered::Scattered::new(128);
        for slot in (8_u32..16).chain([125_u32, 127]) {
            let key = slot::Row::from_slot(slot);
            vec.add(key, f64::from(slot) + 0.5, scattered::Mode::Dense)
                .unwrap();
        }
        vec.rebuild_listed_from_tidy_dense();
        assert_eq!(vec.tracking(), scattered::Index::Listed);
        assert_eq!(vec.count(), 10);
        assert_eq!(
            vec.keys_slice(),
            &[8_u32, 9, 10, 11, 12, 13, 14, 15, 125, 127].map(slot::Row::from_slot)
        );

        // Sub-tolerance noise is zeroed by tidy_listed_from_dense while full chunks are kept.
        let mut dirty = scattered::Scattered::new(128);
        for slot in 0_u32..8 {
            dirty
                .add(slot::Row::from_slot(slot), 2.0, scattered::Mode::Dense)
                .unwrap();
        }
        dirty
            .add(slot::Row::from_slot(20), 1e-16, scattered::Mode::Dense)
            .unwrap();
        dirty
            .add(slot::Row::from_slot(126), -3.0, scattered::Mode::Dense)
            .unwrap();
        dirty.tidy_listed_from_dense();
        assert_eq!(dirty.tracking(), scattered::Index::Listed);
        assert_eq!(dirty.count(), 9);
        assert_eq!(dirty.value(slot::Row::from_slot(20)), Some(0.0));
        assert_eq!(dirty.value(slot::Row::from_slot(126)), Some(-3.0));

        // Dense rebuild always populates sorted Listed keys without touching the bitmap.
        let mut heavy = scattered::Scattered::new(64);
        for slot in 0_u32..48 {
            heavy
                .add(slot::Row::from_slot(slot), 1.0, scattered::Mode::Dense)
                .unwrap();
        }
        heavy.rebuild_listed_from_tidy_dense();
        assert_eq!(heavy.tracking(), scattered::Index::Listed);
        assert_eq!(heavy.count(), 48);
        assert_eq!(heavy.keys_slice().len(), 48);

        // sort_listed sorts out-of-order listed keys without touching the bitmap.
        let mut unsorted = scattered::Scattered::new(64);
        {
            let (values, keys) = unsorted.listed_parts_mut();
            for (slot, val) in [(30_u32, 3.0), (5, 1.0), (12, 2.0)] {
                *values.get_mut(slot as usize).unwrap() = val;
                keys.push(slot::Row::from_slot(slot));
            }
        }
        unsorted.sort_listed();
        assert_eq!(unsorted.tracking(), scattered::Index::Listed);
        assert_eq!(
            unsorted.entries().collect::<Vec<_>>(),
            vec![
                (slot::Row::from_slot(5), 1.0),
                (slot::Row::from_slot(12), 2.0),
                (slot::Row::from_slot(30), 3.0),
            ]
        );
    }

    #[test]
    fn hierarchical_sort_listed_and_tidy_match_sort_across_scaling_ladder() {
        for size in [64_u32, 512, 4_096, 16_384, 200_000] {
            for k in [0_usize, 1, 32, 33, 63, 64, 65, 256, 4_000] {
                if k > size as usize {
                    continue;
                }
                let stride = (size as usize / k.max(1)).max(1);
                let mut slots = Vec::with_capacity(k);
                for i in 0..k {
                    let s = ((i * stride + (i & 3) * 7) % size as usize) as u32;
                    if !slots.contains(&s) {
                        slots.push(s);
                    }
                }

                // 1) sort_listed continuity & repeated reuse cleanly zeroing member + sort_summary.
                let mut vec_listed = scattered::Scattered::new(size);
                {
                    let (values, keys) = vec_listed.listed_parts_mut();
                    for &s in slots.iter().rev() {
                        *values.get_mut(s as usize).unwrap() = f64::from(s) + 1.0;
                        keys.push(slot::Row::from_slot(s));
                    }
                }
                vec_listed.sort_listed();
                let mut expected_slots = slots.clone();
                expected_slots.sort_unstable();
                let got_listed: Vec<u32> = vec_listed
                    .keys()
                    .map(|row| u32::try_from(row.slot()).unwrap())
                    .collect();
                assert_eq!(got_listed, expected_slots, "sort_listed size={size} k={k}");
                assert!(vec_listed.member.words_slice().iter().all(|&w| w == 0));
                assert!(vec_listed.sort_summary.iter().all(|&w| w == 0));

                // 2) tidy (Exact) continuity with cancelled entries and NaN preservation.
                let mut vec_exact = scattered::Scattered::new(size);
                let mut expected_entries = Vec::new();
                for (pos, &s) in slots.iter().rev().enumerate() {
                    let v = match pos % 7 {
                        0 => 1e-16,
                        1 => f64::NAN,
                        _ => f64::from(s) + 2.5,
                    };
                    vec_exact
                        .add(slot::Row::from_slot(s), v, scattered::Mode::Sparse)
                        .unwrap();
                    if v.abs() >= 1e-14 || v.is_nan() {
                        expected_entries.push((s, v.to_bits()));
                    }
                }
                expected_entries.sort_unstable_by_key(|&(s, _)| s);
                vec_exact.tidy();
                let got_entries: Vec<(u32, u64)> = vec_exact
                    .entries()
                    .map(|(row, v)| (u32::try_from(row.slot()).unwrap(), v.to_bits()))
                    .collect();
                assert_eq!(got_entries, expected_entries, "tidy size={size} k={k}");
                assert!(vec_exact.sort_summary.iter().all(|&w| w == 0));
            }
        }
    }

    #[test]
    fn hierarchical_fallbacks_populated_member_duplicates_and_clone_partial_eq() {
        // 1) k > 64 with s_words > 2 * k exercises the sort fallback for both sort_listed and tidy.
        let big_size = 1_000_000_u32;
        let k = 65_usize;
        let mut big_listed = scattered::Scattered::new(big_size);
        let mut big_exact = scattered::Scattered::new(big_size);
        let mut big_slots = Vec::with_capacity(k);
        for i in 0..k {
            let s = u32::try_from(i * 15_000).unwrap();
            big_slots.push(s);
        }
        {
            let (values, keys) = big_listed.listed_parts_mut();
            for &s in big_slots.iter().rev() {
                *values.get_mut(s as usize).unwrap() = f64::from(s) + 1.0;
                keys.push(slot::Row::from_slot(s));
            }
        }
        big_listed.sort_listed();
        assert_eq!(
            big_listed
                .keys()
                .map(|r| u32::try_from(r.slot()).unwrap())
                .collect::<Vec<_>>(),
            big_slots
        );
        for &s in big_slots.iter().rev() {
            big_exact
                .add(slot::Row::from_slot(s), 3.0, scattered::Mode::Sparse)
                .unwrap();
        }
        big_exact.tidy();
        assert_eq!(
            big_exact
                .keys()
                .map(|r| u32::try_from(r.slot()).unwrap())
                .collect::<Vec<_>>(),
            big_slots
        );

        // 2) sort_listed with MemberBitmap::Populated falls back safely without clearing member bits.
        let mut pop_vec = scattered::Scattered::new(200_000);
        for i in 0_u32..70 {
            pop_vec
                .add(
                    slot::Row::from_slot(i * 2_000),
                    1.0,
                    scattered::Mode::Sparse,
                )
                .unwrap();
        }
        assert_eq!(pop_vec.member_state, scattered::MemberBitmap::Populated);
        pop_vec.sort_listed();
        assert!(pop_vec.member.contains(0));
        assert!(pop_vec.sort_summary.iter().all(|&w| w == 0));

        // 3) Defensive ok = false fallback on duplicate key in listed_parts_mut cleans up member + summary.
        let mut dup_vec = scattered::Scattered::new(16_384);
        {
            let (values, keys) = dup_vec.listed_parts_mut();
            for i in (0_u32..70).rev() {
                let s = i * 200;
                *values.get_mut(s as usize).unwrap() = 2.0;
                keys.push(slot::Row::from_slot(s));
            }
            keys.push(slot::Row::from_slot(400));
        }
        dup_vec.sort_listed();
        assert!(dup_vec.member.words_slice().iter().all(|&w| w == 0));
        assert!(dup_vec.sort_summary.iter().all(|&w| w == 0));
        assert_eq!(dup_vec.count(), 71);

        // 4) Clone, PartialEq, and resize stay consistent around hierarchical operations.
        let mut a = scattered::Scattered::new(20_000);
        let mut b = scattered::Scattered::new(20_000);
        for i in 0_u32..70 {
            let s = i * 250;
            a.add(slot::Row::from_slot(s), 1.0, scattered::Mode::Sparse)
                .unwrap();
            b.add(slot::Row::from_slot(s), 1.0, scattered::Mode::Sparse)
                .unwrap();
        }
        a.tidy();
        let a_clone = a.clone();
        b.sort_listed();
        b.tidy();
        assert_eq!(a, a_clone);
        a.resize(30_000);
        a.add(slot::Row::from_slot(25_000), 4.0, scattered::Mode::Sparse)
            .unwrap();
        a.tidy();
        assert_eq!(a.count(), 1);
        assert!(a.sort_summary.iter().all(|&w| w == 0));
    }

    #[test]
    fn load_sorted_column_for_mode_matches_add_tidy_and_load_for_mode() {
        let rows = 20_u32;
        let keys = [
            slot::Row::from_slot(1),
            slot::Row::from_slot(4),
            slot::Row::from_slot(9),
            slot::Row::from_slot(12),
            slot::Row::from_slot(18),
        ];
        let values = [2.5, -0.0, 1e-16, -3.0, f64::NAN];

        for mode in [scattered::Mode::Sparse, scattered::Mode::Dense] {
            let mut via_rhs = scattered::Scattered::new(rows);
            for (&k, &v) in keys.iter().zip(&values) {
                via_rhs.add(k, v, scattered::Mode::Sparse).unwrap();
            }
            via_rhs.tidy();
            let mut expected = scattered::Scattered::new(rows);
            expected.load_for_mode(&via_rhs, mode).unwrap();

            let mut direct = scattered::Scattered::new(rows);
            direct
                .load_sorted_column_for_mode(scattered::SortedColumn::Slice(&keys, &values), mode)
                .unwrap();

            assert_eq!(direct.tracking(), expected.tracking());
            assert_eq!(
                direct
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(direct.keys_slice(), expected.keys_slice());
            if mode == scattered::Mode::Sparse {
                assert_eq!(direct.pattern(), scattered::Pattern::Tidy);
                assert_eq!(direct.member_state, scattered::MemberBitmap::Populated);
            }

            // Single-entry logical variant (-1.0) matches as well.
            let single_key = slot::Row::from_slot(7);
            let mut via_single_rhs = scattered::Scattered::new(rows);
            via_single_rhs
                .add(single_key, -1.0, scattered::Mode::Sparse)
                .unwrap();
            via_single_rhs.tidy();
            let mut expected_single = scattered::Scattered::new(rows);
            expected_single
                .load_for_mode(&via_single_rhs, mode)
                .unwrap();

            let mut direct_single = scattered::Scattered::new(rows);
            direct_single
                .load_sorted_column_for_mode(
                    scattered::SortedColumn::Single(single_key, -1.0),
                    mode,
                )
                .unwrap();

            assert_eq!(direct_single.tracking(), expected_single.tracking());
            assert_eq!(
                direct_single
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected_single
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(direct_single.keys_slice(), expected_single.keys_slice());
        }
    }

    #[test]
    fn extract_tidy_entries_into_matches_tidy_without_touching_member_or_index() {
        for size in [5_u32, 8, 13, 19] {
            let mut direct = scattered::Scattered::<slot::Row>::new(size);
            let mut ref_vec = scattered::Scattered::<slot::Row>::new(size);
            direct.set_lost();
            ref_vec.set_lost();
            for slot in 0..size {
                let v = match slot % 5 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 1e-16,
                    3 => f64::from(slot) + 1.5,
                    _ => -f64::from(slot) - 0.25,
                };
                *direct.values_mut().get_mut(slot as usize).unwrap() = v;
                *ref_vec.values_mut().get_mut(slot as usize).unwrap() = v;
            }
            if size >= 12 {
                *direct.values_mut().get_mut(11).unwrap() = f64::NAN;
                *ref_vec.values_mut().get_mut(11).unwrap() = f64::NAN;
            }

            let mut direct_out = vec![(slot::Row::from_slot(0), 99.0)];
            direct.extract_tidy_entries_into(&mut direct_out);

            ref_vec.tidy();
            let mut expected_out = Vec::new();
            ref_vec.copy_entries_into(&mut expected_out).unwrap();

            assert_eq!(direct.tracking(), scattered::Index::Lost);
            assert_eq!(direct.member_state, scattered::MemberBitmap::Clear);
            assert!(direct.keys_slice().is_empty());
            assert!(direct.member.words_slice().iter().all(|&w| w == 0));

            assert_eq!(
                direct_out
                    .iter()
                    .map(|&(r, v)| (r, v.to_bits()))
                    .collect::<Vec<_>>(),
                expected_out
                    .iter()
                    .map(|&(r, v)| (r, v.to_bits()))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                direct
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                ref_vec
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
}
