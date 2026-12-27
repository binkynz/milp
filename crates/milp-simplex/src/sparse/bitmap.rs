//! Bitset storage holding membership in slot order so draining runs linearly over set words.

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

    // Holds the slots of `other`, which has the same room, and no others.
    pub(crate) fn copy_from(&mut self, other: &Bitmap) {
        self.words.clone_from(&other.words);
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

#[cfg(test)]
mod tests {
    use crate::sparse::bitmap;

    enum Direction {
        Forward,
        Backward,
    }

    impl bitmap::Bitmap {
        // Every slot held, in the direction's order, emptying the set as it goes.
        fn drain(&mut self, direction: Direction, each: impl FnMut(u32)) {
            self.drain_range(direction, 0, self.words.len(), each);
        }

        // Every slot held within words `start..end`, in the direction's order, emptying them as it
        // goes.
        fn drain_range(
            &mut self,
            direction: Direction,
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
                Direction::Forward => {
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
                Direction::Backward => {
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

    fn drained(bitmap: &mut bitmap::Bitmap, direction: Direction) -> Vec<u32> {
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
        assert_eq!(drained(&mut bitmap, Direction::Forward), sorted);
        assert!(drained(&mut bitmap, Direction::Forward).is_empty());

        for slot in slots {
            bitmap.insert(slot);
        }
        sorted.reverse();
        assert_eq!(drained(&mut bitmap, Direction::Backward), sorted);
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
        assert_eq!(drained(&mut bitmap, Direction::Forward), vec![64, 70, 140]);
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
        assert_eq!(drained(&mut bitmap, Direction::Backward), vec![999]);
    }

    #[test]
    fn drain_range_visits_and_clears_only_the_selected_word_window() {
        let mut bitmap = bitmap::Bitmap::new(320);
        for slot in [3_u32, 65, 130, 190, 260] {
            bitmap.insert(slot);
        }
        let mut mid = Vec::new();
        bitmap.drain_range(Direction::Forward, 1, 3, |s| mid.push(s));
        assert_eq!(mid, vec![65, 130, 190]);
        assert!(bitmap.contains(3));
        assert!(bitmap.contains(260));
        assert!(!bitmap.contains(65));
        assert!(!bitmap.contains(190));

        bitmap.insert(70);
        bitmap.insert(185);
        let mut rev = Vec::new();
        bitmap.drain_range(Direction::Backward, 1, 3, |s| rev.push(s));
        assert_eq!(rev, vec![185, 70]);
        assert_eq!(drained(&mut bitmap, Direction::Forward), vec![3, 260]);
    }
}
