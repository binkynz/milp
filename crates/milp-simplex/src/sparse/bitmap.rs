//! Bitset storage holding membership in slot order so draining runs linearly over set words,
//! with a 2-level 64-ary hierarchical summary bitset ([`HierBitmap`]) for sparse draining over
//! large domains in `O(nnz + N / 4096)` word inspections.

use crate::factor::route as reach;

// Slots held one bit each in words of 64. Listing passes over the words in one direction,
// so the slots come out in slot order without a comparison.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Bitmap {
    words: Vec<u64>,
}

impl Bitmap {
    pub(crate) const BITS: u32 = u64::BITS;

    // Room for `size` slots, all empty.
    pub(crate) fn new(size: u32) -> Bitmap {
        Bitmap {
            words: vec![0; Bitmap::words_for(size)],
        }
    }

    pub(crate) fn words_for(size: u32) -> usize {
        size.div_ceil(Bitmap::BITS) as usize
    }

    pub(crate) fn words(&self) -> usize {
        self.words.len()
    }

    // Room for at least `size` slots. The slots held stay; new ones are empty.
    pub(crate) fn reserve(&mut self, size: u32) {
        let words = Bitmap::words_for(size);
        if self.words.len() < words {
            self.words.resize(words, 0);
        }
    }

    pub(crate) fn resize(&mut self, size: u32) {
        self.words.resize(Bitmap::words_for(size), 0);
    }

    #[inline]
    pub(crate) fn contains(&self, slot: u32) -> bool {
        self.words
            .get((slot / Bitmap::BITS) as usize)
            .is_some_and(|word| word & Bitmap::bit(slot) != 0)
    }

    // Holds the slot; false when it already was or lies outside the room.
    #[inline]
    pub(crate) fn insert(&mut self, slot: u32) -> bool {
        let Some(word) = self.words.get_mut((slot / Bitmap::BITS) as usize) else {
            return false;
        };
        let held = *word & Bitmap::bit(slot) != 0;
        *word |= Bitmap::bit(slot);
        !held
    }

    pub(crate) fn remove(&mut self, slot: u32) {
        if let Some(word) = self.words.get_mut((slot / Bitmap::BITS) as usize) {
            *word &= !Bitmap::bit(slot);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.words.fill(0);
    }

    // The words in slot order, 64 slots each, the lowest slot in the lowest bit.
    #[inline]
    pub(crate) fn words_slice(&self) -> &[u64] {
        &self.words
    }

    // The words in slot order, 64 slots each, the lowest slot in the lowest bit.
    pub(crate) fn words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }

    fn bit(slot: u32) -> u64 {
        1 << (slot % Bitmap::BITS)
    }
}

// 2-level 64-ary bitset with O(N / 4096) summary words so sparse draining skips empty regions.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct HierBitmap {
    words: Vec<u64>,
    summary: Vec<u64>,
    min_summary: usize,
    max_summary: usize,
}

impl Default for HierBitmap {
    fn default() -> HierBitmap {
        HierBitmap {
            words: Vec::new(),
            summary: Vec::new(),
            min_summary: usize::MAX,
            max_summary: 0,
        }
    }
}

impl Clone for HierBitmap {
    fn clone(&self) -> HierBitmap {
        HierBitmap {
            words: self.words.clone(),
            summary: self.summary.clone(),
            min_summary: self.min_summary,
            max_summary: self.max_summary,
        }
    }

    fn clone_from(&mut self, source: &HierBitmap) {
        self.words.clone_from(&source.words);
        self.summary.clone_from(&source.summary);
        self.min_summary = source.min_summary;
        self.max_summary = source.max_summary;
    }
}

impl HierBitmap {
    pub(crate) fn summary_words_for(size: u32) -> usize {
        Bitmap::words_for(size).div_ceil(Bitmap::BITS as usize)
    }

    pub(crate) fn reserve(&mut self, size: u32) {
        let words = Bitmap::words_for(size);
        if self.words.len() < words {
            self.words.resize(words, 0);
        }
        let s_words = words.div_ceil(Bitmap::BITS as usize);
        if self.summary.len() < s_words {
            self.summary.resize(s_words, 0);
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, slot: u32) -> bool {
        let w_idx = (slot / Bitmap::BITS) as usize;
        let s_idx = w_idx >> 6;
        let Some(word) = self.words.get_mut(w_idx) else {
            return false;
        };
        let Some(s_word) = self.summary.get_mut(s_idx) else {
            return false;
        };
        let bit = Bitmap::bit(slot);
        let held = *word & bit != 0;
        *word |= bit;
        *s_word |= 1_u64 << (w_idx & 63);
        self.min_summary = self.min_summary.min(s_idx);
        self.max_summary = self.max_summary.max(s_idx);
        !held
    }

    pub(crate) fn clear(&mut self) {
        if self.min_summary <= self.max_summary {
            let start = self.min_summary;
            let end = self.max_summary.saturating_add(1).min(self.summary.len());
            if let Some(summary_slice) = self.summary.get_mut(start..end) {
                for (offset, s_slot) in summary_slice.iter_mut().enumerate() {
                    let mut sm = *s_slot;
                    if sm == 0 {
                        continue;
                    }
                    *s_slot = 0;
                    let s_base = (start + offset) << 6;
                    while sm != 0 {
                        let sw_bit = sm.trailing_zeros() as usize;
                        sm &= sm - 1;
                        if let Some(w_slot) = self.words.get_mut(s_base + sw_bit) {
                            *w_slot = 0;
                        }
                    }
                }
            }
        }
        self.min_summary = usize::MAX;
        self.max_summary = 0;
    }

    // Puts `slots` in the direction's order on an empty set, by a pass over every word below `size`
    // that leaves the summary out of it, and leaves the set empty. `false` if a slot is not below
    // `size` or is there twice.
    pub(crate) fn order_dense(
        &mut self,
        direction: reach::Direction,
        size: u32,
        slots: &mut [u32],
    ) -> bool {
        let Some(words) = self.words.get_mut(..Bitmap::words_for(size)) else {
            return false;
        };
        let mut sound = true;
        for &slot in slots.iter() {
            sound &= slot < size;
            if let Some(word) = words.get_mut((slot / Bitmap::BITS) as usize) {
                sound &= *word & Bitmap::bit(slot) == 0;
                *word |= Bitmap::bit(slot);
            }
        }
        match direction {
            reach::Direction::Forward => list_words(words, slots.iter_mut()),
            reach::Direction::Backward => list_words(words, slots.iter_mut().rev()),
        }
        sound
    }

    pub(crate) fn drain(&mut self, direction: reach::Direction, mut each: impl FnMut(u32)) {
        if self.min_summary > self.max_summary {
            return;
        }
        let start = self.min_summary;
        let end = self.max_summary.saturating_add(1).min(self.summary.len());
        self.min_summary = usize::MAX;
        self.max_summary = 0;
        let Some(summary_slice) = self.summary.get_mut(start..end) else {
            return;
        };
        match direction {
            reach::Direction::Forward => {
                for (offset, s_slot) in summary_slice.iter_mut().enumerate() {
                    let mut sm = *s_slot;
                    if sm == 0 {
                        continue;
                    }
                    *s_slot = 0;
                    let s_base = (start + offset) << 6;
                    while sm != 0 {
                        let sw_bit = sm.trailing_zeros() as usize;
                        sm &= sm - 1;
                        let w_idx = s_base + sw_bit;
                        let Some(w_slot) = self.words.get_mut(w_idx) else {
                            continue;
                        };
                        let mut bits = *w_slot;
                        if bits == 0 {
                            continue;
                        }
                        *w_slot = 0;
                        let base = u32::try_from(w_idx)
                            .unwrap_or(u32::MAX)
                            .saturating_mul(Bitmap::BITS);
                        while bits != 0 {
                            each(base.saturating_add(bits.trailing_zeros()));
                            bits &= bits - 1;
                        }
                    }
                }
            }
            reach::Direction::Backward => {
                for (offset, s_slot) in summary_slice.iter_mut().enumerate().rev() {
                    let mut sm = *s_slot;
                    if sm == 0 {
                        continue;
                    }
                    *s_slot = 0;
                    let s_base = (start + offset) << 6;
                    while sm != 0 {
                        let sw_bit = 63 - sm.leading_zeros() as usize;
                        sm &= !(1_u64 << sw_bit);
                        let w_idx = s_base + sw_bit;
                        let Some(w_slot) = self.words.get_mut(w_idx) else {
                            continue;
                        };
                        let mut bits = *w_slot;
                        if bits == 0 {
                            continue;
                        }
                        *w_slot = 0;
                        let base = u32::try_from(w_idx)
                            .unwrap_or(u32::MAX)
                            .saturating_mul(Bitmap::BITS);
                        while bits != 0 {
                            let bit = Bitmap::BITS - 1 - bits.leading_zeros();
                            each(base.saturating_add(bit));
                            bits &= !(1_u64 << bit);
                        }
                    }
                }
            }
        }
    }
}

// Writes the slots the words hold to `lanes`, lowest first, and empties the words.
#[inline]
fn list_words<'a>(words: &mut [u64], mut lanes: impl Iterator<Item = &'a mut u32>) {
    let mut base = 0_u32;
    for word in words {
        let mut bits = std::mem::take(word);
        while bits != 0 {
            if let Some(lane) = lanes.next() {
                *lane = base.wrapping_add(bits.trailing_zeros());
            }
            bits &= bits - 1;
        }
        base = base.wrapping_add(Bitmap::BITS);
    }
}

#[cfg(test)]
mod tests {
    use crate::factor::route as reach;
    use crate::sparse::bitmap;

    impl bitmap::Bitmap {
        // Every slot held, in the direction's order, emptying the set as it goes.
        pub(crate) fn drain(&mut self, direction: reach::Direction, each: impl FnMut(u32)) {
            self.drain_range(direction, 0, self.words.len(), each);
        }

        // Every slot held within words `start..end`, in the direction's order, emptying them as it
        // goes.
        pub(crate) fn drain_range(
            &mut self,
            direction: reach::Direction,
            start: usize,
            end: usize,
            mut each: impl FnMut(u32),
        ) {
            let end = end.min(self.words.len());
            let start = start.min(end);
            let Some(slice) = self.words.get_mut(start..end) else {
                return;
            };
            let first = u32::try_from(start).unwrap_or(u32::MAX);
            let last = u32::try_from(end).unwrap_or(u32::MAX);
            let words = (first..last).zip(slice.iter_mut());
            match direction {
                reach::Direction::Forward => {
                    for (at, word) in words {
                        let mut bits = *word;
                        if bits == 0 {
                            continue;
                        }
                        *word = 0;
                        let base = at.saturating_mul(bitmap::Bitmap::BITS);
                        while bits != 0 {
                            each(base.saturating_add(bits.trailing_zeros()));
                            bits &= bits - 1;
                        }
                    }
                }
                reach::Direction::Backward => {
                    for (at, word) in words.rev() {
                        let mut bits = *word;
                        if bits == 0 {
                            continue;
                        }
                        *word = 0;
                        let base = at.saturating_mul(bitmap::Bitmap::BITS);
                        while bits != 0 {
                            let bit = bitmap::Bitmap::BITS - 1 - bits.leading_zeros();
                            each(base.saturating_add(bit));
                            bits &= !(1_u64 << bit);
                        }
                    }
                }
            }
        }

        // Every slot held, in slot order; a slot `keep` refuses is removed.
        pub(crate) fn retain(&mut self, mut keep: impl FnMut(u32) -> bool) {
            let count = u32::try_from(self.words.len()).unwrap_or(u32::MAX);
            for (at, word) in (0..count).zip(self.words.iter_mut()) {
                let orig = *word;
                if orig == 0 {
                    continue;
                }
                let mut rest = orig;
                let mut kept = orig;
                while rest != 0 {
                    let bit = rest.trailing_zeros();
                    rest &= rest - 1;
                    if !keep(at * bitmap::Bitmap::BITS + bit) {
                        kept &= !(1 << bit);
                    }
                }
                if kept != orig {
                    *word = kept;
                }
            }
        }
    }

    impl bitmap::HierBitmap {
        pub(crate) fn is_clean_empty(&self) -> bool {
            self.min_summary > self.max_summary
                && self.summary.iter().all(|&w| w == 0)
                && self.words.iter().all(|&w| w == 0)
        }
    }

    fn drained(bitmap: &mut bitmap::Bitmap, direction: reach::Direction) -> Vec<u32> {
        let mut slots = Vec::new();
        bitmap.drain(direction, |slot| slots.push(slot));
        slots
    }

    #[test]
    fn draining_lists_every_slot_in_order_and_empties_the_set() {
        let slots = [130_u32, 0, 63, 64, 7, 199, 65, 128];
        let mut bitmap = bitmap::Bitmap::new(200);
        for slot in slots {
            assert!(bitmap.insert(slot));
        }
        assert!(!bitmap.insert(7));
        assert!(!bitmap.insert(200 + 64));

        let mut sorted = slots.to_vec();
        sorted.sort_unstable();
        assert_eq!(drained(&mut bitmap, reach::Direction::Forward), sorted);
        assert!(drained(&mut bitmap, reach::Direction::Forward).is_empty());

        for slot in slots {
            bitmap.insert(slot);
        }
        sorted.reverse();
        assert_eq!(drained(&mut bitmap, reach::Direction::Backward), sorted);
        assert!(slots.iter().all(|&slot| !bitmap.contains(slot)));
    }

    #[test]
    fn retaining_removes_only_the_refused_slots_and_visits_in_order() {
        let mut bitmap = bitmap::Bitmap::new(300);
        for slot in [5_u32, 70, 71, 140, 299, 64] {
            bitmap.insert(slot);
        }
        let mut seen = Vec::new();
        bitmap.retain(|slot| {
            seen.push(slot);
            slot % 2 == 0
        });
        assert_eq!(seen, vec![5, 64, 70, 71, 140, 299]);
        assert_eq!(
            drained(&mut bitmap, reach::Direction::Forward),
            vec![64, 70, 140]
        );
    }

    #[test]
    fn reserving_keeps_the_slots_held() {
        let mut bitmap = bitmap::Bitmap::new(10);
        bitmap.insert(9);
        bitmap.reserve(1000);
        assert!(bitmap.contains(9));
        assert!(bitmap.insert(999));
        bitmap.remove(9);
        assert!(!bitmap.contains(9));
        assert_eq!(drained(&mut bitmap, reach::Direction::Backward), vec![999]);
    }

    #[test]
    fn drain_range_visits_and_clears_only_the_selected_word_window() {
        let mut bitmap = bitmap::Bitmap::new(320);
        for slot in [3_u32, 65, 130, 190, 260] {
            bitmap.insert(slot);
        }
        let mut mid = Vec::new();
        bitmap.drain_range(reach::Direction::Forward, 1, 3, |s| mid.push(s));
        assert_eq!(mid, vec![65, 130, 190]);
        assert!(bitmap.contains(3));
        assert!(bitmap.contains(260));
        assert!(!bitmap.contains(65));
        assert!(!bitmap.contains(190));

        bitmap.insert(70);
        bitmap.insert(185);
        let mut rev = Vec::new();
        bitmap.drain_range(reach::Direction::Backward, 1, 3, |s| rev.push(s));
        assert_eq!(rev, vec![185, 70]);
        assert_eq!(
            drained(&mut bitmap, reach::Direction::Forward),
            vec![3, 260]
        );
    }

    #[test]
    fn hier_bitmap_drains_sparse_cross_summary_words_and_reuses_cleanly() {
        let mut hb = bitmap::HierBitmap::default();
        assert_eq!(hb, bitmap::HierBitmap::default());

        // Drain empty before reserve is a no-op.
        let mut empty = Vec::new();
        hb.drain(reach::Direction::Forward, |s| empty.push(s));
        assert!(empty.is_empty());

        let size = 200_000_u32;
        hb.reserve(size);
        let slots = [
            199_999_u32,
            0,
            4_095,
            4_096,
            4_097,
            8_191,
            8_192,
            65_535,
            65_536,
            131_072,
            1,
            63,
            64,
        ];
        for &s in &slots {
            assert!(hb.insert(s));
        }
        assert!(!hb.insert(4_096));
        assert!(!hb.insert(size + 64));

        let mut expected = slots.to_vec();
        expected.sort_unstable();

        let mut fwd = Vec::new();
        hb.drain(reach::Direction::Forward, |s| fwd.push(s));
        assert_eq!(fwd, expected);

        // Drain again while empty yields nothing.
        let mut again = Vec::new();
        hb.drain(reach::Direction::Backward, |s| again.push(s));
        assert!(again.is_empty());

        // Reuse cleanly in Backward direction on a distinct subset.
        let second = [5_u32, 4_200, 90_000, 199_990];
        for &s in &second {
            assert!(hb.insert(s));
        }
        let mut rev_expected = second.to_vec();
        rev_expected.sort_unstable();
        rev_expected.reverse();
        let mut bwd = Vec::new();
        hb.drain(reach::Direction::Backward, |s| bwd.push(s));
        assert_eq!(bwd, rev_expected);
        assert!(hb.is_clean_empty());

        // Insert before reserve returns false; shrinking reserve(0)/reserve(64) preserves capacity.
        let mut unreserved = bitmap::HierBitmap::default();
        assert!(!unreserved.insert(0));
        unreserved.reserve(20_000);
        unreserved.reserve(0);
        unreserved.reserve(64);
        // min_summary == max_summary > 0 (start > 0 offset arithmetic) in Forward and Backward.
        for &s in &[8_200_u32, 9_500, 12_200] {
            assert!(unreserved.insert(s));
        }
        let cloned = unreserved.clone();
        let mut cloned_fwd = Vec::new();
        let mut copy = cloned;
        copy.drain(reach::Direction::Forward, |s| cloned_fwd.push(s));
        assert_eq!(cloned_fwd, vec![8_200, 9_500, 12_200]);

        hb.clone_from(&unreserved);
        let mut start_nonzero_bwd = Vec::new();
        hb.drain(reach::Direction::Backward, |s| start_nonzero_bwd.push(s));
        assert_eq!(start_nonzero_bwd, vec![12_200, 9_500, 8_200]);
        assert!(hb.is_clean_empty());
    }
}
