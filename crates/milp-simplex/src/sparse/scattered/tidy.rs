//! Tidying, dense detection, summary-bitset sorting, and key extraction for [`super::Scattered`].

use milp_core::index;

use crate::policy;
use crate::sparse::bitmap;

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

// Lists a word's members in slot order past the first `kept` keys of `index` and drops those that
// cancelled. Which of them did follows no pattern a processor can predict, so every key is written
// and only a kept one moves the end past it. The keys the index held before are written over.
#[inline]
fn tidy_member_word<I: index::Key>(
    values: &mut [f64],
    word: &mut u64,
    base: u32,
    (index, kept): (&mut Vec<I>, &mut usize),
) {
    const MAGNITUDE: u64 = !(1 << 63);
    let least = policy::ZERO.to_bits();
    let mut rest = *word;
    let mut dropped = 0_u64;
    while rest != 0 {
        let bit = rest.trailing_zeros();
        rest &= rest - 1;
        let key = I::from_slot(base.saturating_add(bit));
        match index.get_mut(*kept) {
            Some(lane) => *lane = key,
            None => index.push(key),
        }
        let keep = values.get_mut(bit as usize).map_or(0, |entry| {
            let bits = entry.to_bits();
            let keep = u64::from(bits & MAGNITUDE >= least);
            *entry = f64::from_bits(bits & keep.wrapping_neg());
            keep
        });
        dropped |= (keep ^ 1) << bit;
        *kept += usize::from(keep != 0);
    }
    if dropped != 0 {
        *word &= !dropped;
    }
}

// Fast slice-backed variant of `tidy_member_word` that avoids reloading `Vec::len` and
// `Vec::as_mut_ptr` per set bit. Stays branchless because which entries cancelled follows no
// pattern a processor can predict, so every key is written, dropped values are masked to `+0.0`,
// and only a kept entry advances `kept`. Returns `true` if `out` ran out of room before the word
// finished (impossible while `member` agrees with `index`), leaving dropped values zeroed and
// bits cleared so the caller can restart with `tidy_member_word`.
#[inline]
fn tidy_member_word_into<I: index::Key>(
    values: &mut [f64],
    word: &mut u64,
    base: u32,
    (out, kept): (&mut [I], &mut usize),
) -> bool {
    const MAGNITUDE: u64 = !(1 << 63);
    let least = policy::ZERO.to_bits();
    let mut rest = *word;
    let mut local = *kept;
    let mut dropped = 0_u64;
    let mut overflow = false;
    while rest != 0 {
        let Some(lane) = out.get_mut(local) else {
            overflow = true;
            break;
        };
        let bit = rest.trailing_zeros();
        rest &= rest - 1;
        *lane = I::from_slot(base.saturating_add(bit));
        let keep = values.get_mut(bit as usize).map_or(0, |entry| {
            let bits = entry.to_bits();
            let keep = u64::from(bits & MAGNITUDE >= least);
            *entry = f64::from_bits(bits & keep.wrapping_neg());
            keep
        });
        dropped |= (keep ^ 1) << bit;
        local += usize::from(keep != 0);
    }
    *kept = local;
    if dropped != 0 {
        *word &= !dropped;
    }
    overflow
}

impl<I: index::Key + Ord> super::Scattered<I> {
    // Puts the pattern in slot order and drops entries that cancelled. A tracked pattern is
    // ordered by a pass over its members' words when it holds enough entries a word, else by a
    // sort; an untracked one is rebuilt by a scan of the values, which finds the same keys in the
    // same order: outside the pattern every value is zero. All three keep a NaN, which compares
    // false, so that the checks downstream see it.
    pub(crate) fn tidy(&mut self) {
        if self.tracking == super::Index::Exact {
            let words =
                bitmap::Bitmap::words_for(u32::try_from(self.value.len()).unwrap_or(u32::MAX));
            let s_words = words.div_ceil(bitmap::Bitmap::BITS as usize);
            let k = self.index.len();
            if words <= k.saturating_mul(Self::FLAT_WORDS_PER_ENTRY) {
                let value = &mut self.value;
                let member_words = self.member.words_mut();
                let mut kept = 0_usize;
                let mut base = 0_u32;
                let mut overflow = false;
                {
                    let out = self.index.as_mut_slice();
                    let (chunks, rem) = value.as_chunks_mut::<{ bitmap::Bitmap::BITS as usize }>();
                    let n_chunks = chunks.len();
                    for (values, word) in chunks.iter_mut().zip(member_words.iter_mut()) {
                        if *word != 0 && tidy_member_word_into(values, word, base, (out, &mut kept))
                        {
                            overflow = true;
                            break;
                        }
                        base = base.saturating_add(bitmap::Bitmap::BITS);
                    }
                    if !overflow
                        && !rem.is_empty()
                        && let Some(word) = member_words.get_mut(n_chunks)
                        && *word != 0
                        && tidy_member_word_into(rem, word, base, (out, &mut kept))
                    {
                        overflow = true;
                    }
                }
                if overflow {
                    // The first pass leaves dropped values zeroed and bits cleared, so restarting
                    // from word 0 finishes cleanly into the growable `index` buffer.
                    kept = 0;
                    base = 0;
                    for (values, word) in value
                        .chunks_mut(bitmap::Bitmap::BITS as usize)
                        .zip(member_words.iter_mut())
                    {
                        if *word != 0 {
                            tidy_member_word(values, word, base, (&mut self.index, &mut kept));
                        }
                        base = base.saturating_add(bitmap::Bitmap::BITS);
                    }
                }
                self.index.truncate(kept);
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
                    let mut kept = 0_usize;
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
                            tidy_member_word(chunk, word, base, (index, &mut kept));
                        } else {
                            *word = 0;
                        }
                    });
                    self.index.truncate(kept);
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
                super::MemberBitmap::Clear
            } else {
                super::MemberBitmap::Populated
            };
            self.dense_count = 0;
            self.tracking = super::Index::Exact;
        }
        self.pattern = super::Pattern::Tidy;
    }

    pub(crate) fn promote_listed_to_exact(&mut self) {
        self.restore_member();
        self.tracking = super::Index::Exact;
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
            && self.member_state == super::MemberBitmap::Clear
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
        self.tracking = super::Index::Listed;
        self.pattern = super::Pattern::Tidy;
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
        self.tracking = super::Index::Listed;
        self.pattern = super::Pattern::Tidy;
    }

    // Tidies a dense-written vector in place and records every kept key in ascending slot order
    // (`Index::Listed`) without populating `member`, for solve outputs that are only read.
    pub(crate) fn tidy_listed_from_dense(&mut self) {
        if self.tracking == super::Index::Exact {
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
        self.tracking = super::Index::Listed;
        self.pattern = super::Pattern::Tidy;
    }

    // Drops sub-tolerance entries from a dense-written vector without populating `member`. While
    // the kept count stays below 3/4 of the vector length, records the sorted sparse index
    // (`Index::Listed`) so downstream scans touch only nonzeros; once denser, switches to a
    // branchless count-only loop (`Index::Lost`) to avoid writing a huge index vector.
    pub(crate) fn tidy_dense(&mut self) {
        if self.tracking == super::Index::Exact {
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
            self.tracking = super::Index::Listed;
        } else if count.saturating_mul(4) < self.value.len() {
            // Post-cancellation sparsity is below 1/4 even when sampling saw dense entries;
            // recover `Index::Listed` so downstream CHUZC and dual updates remain O(nnz).
            self.rebuild_listed_from_tidy_dense();
            return;
        } else {
            self.dense_count = count;
            self.tracking = super::Index::Lost;
        }
        self.pattern = super::Pattern::Tidy;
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
        self.tracking = super::Index::Lost;
        self.pattern = super::Pattern::Tidy;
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
