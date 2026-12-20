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
mod tests;
