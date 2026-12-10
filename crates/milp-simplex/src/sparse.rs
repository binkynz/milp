//! Compressed sparse line storage (`Lines`), dense bitmaps (`bitmap`), and scattered workspace
//! accumulators (`scattered`) backing the simplex constraint matrix and factorizations.

pub(crate) mod scattered;

use crate::index;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Lines<I, V = i64> {
    start: Vec<u32>,
    index: Vec<I>,
    value: Vec<V>,
}

impl<I: index::Key, V: Copy + Default> Lines<I, V> {
    pub(crate) fn from_lines<L, E>(lines: L) -> Lines<I, V>
    where
        L: IntoIterator<Item = E>,
        E: IntoIterator<Item = (I, V)>,
    {
        let mut start = vec![0];
        let mut index = Vec::new();
        let mut value = Vec::new();

        for line in lines {
            for (entry, coefficient) in line {
                index.push(entry);
                value.push(coefficient);
            }
            start.push(u32::try_from(index.len()).unwrap_or(u32::MAX));
        }

        Lines {
            start,
            index,
            value,
        }
    }

    pub(crate) fn transposed<J: index::Key>(&self, width: u32) -> Lines<J, V> {
        let mut start = vec![0_u32; width as usize + 1];
        for entry in &self.index {
            if let Some(count) = start.get_mut(entry.slot() + 1) {
                *count += 1;
            }
        }

        let mut total = 0;
        for slot in &mut start {
            total += *slot;
            *slot = total;
        }

        let mut cursor = start.clone();
        let mut index = vec![J::from_slot(0); self.index.len()];
        let mut value = vec![V::default(); self.value.len()];
        for line in 0..self.count() {
            for (entry, coefficient) in self.line(line).into_iter().flatten() {
                let Some(next) = cursor.get_mut(entry.slot()) else {
                    continue;
                };
                if let (Some(slot), Some(stored)) =
                    (index.get_mut(*next as usize), value.get_mut(*next as usize))
                {
                    *slot = J::from_slot(line);
                    *stored = coefficient;
                    *next += 1;
                }
            }
        }

        Lines {
            start,
            index,
            value,
        }
    }

    // One line of the transposed view added to this one: each entry, whose key names one of
    // this view's lines, goes at the end of that line, as `transposed` places the entries of
    // the last line it reads. Lines move right in one pass from the last, so adding a line costs
    // a copy of the entries, not the transpose's scattered writes. An entry naming a line
    // beyond the view is left out, as `transposed` leaves it out.
    pub(crate) fn extend_across<J: index::Key>(
        &mut self,
        line: I,
        entries: impl IntoIterator<Item = (J, V)>,
    ) where
        I: Copy,
    {
        let lines = self.count() as usize;
        let mut added: Vec<(usize, V)> = entries
            .into_iter()
            .map(|(entry, value)| (entry.slot(), value))
            .filter(|&(slot, _)| slot < lines)
            .collect();
        if added.is_empty() {
            return;
        }
        added.sort_by_key(|&(slot, _)| slot);

        let old = self.index.len();
        self.index.resize(old + added.len(), line);
        self.value.resize(old + added.len(), V::default());
        let mut shift = added.len();
        let mut pending = added.len();
        for slot in (0..lines).rev() {
            let (Some(&begin), Some(&end)) = (self.start.get(slot), self.start.get(slot + 1))
            else {
                return;
            };
            let (begin, end) = (begin as usize, end as usize);
            let first = added.get(..pending).map_or(pending, |head| {
                pending - head.iter().rev().take_while(|&&(at, _)| at == slot).count()
            });
            let here = pending - first;
            let moved = shift - here;
            if moved > 0 {
                self.index.copy_within(begin..end, begin + moved);
                self.value.copy_within(begin..end, begin + moved);
            }
            for (offset, &(_, value)) in added.get(first..pending).into_iter().flatten().enumerate()
            {
                let at = end + moved + offset;
                if let (Some(slot), Some(stored)) = (self.index.get_mut(at), self.value.get_mut(at))
                {
                    *slot = line;
                    *stored = value;
                }
            }
            if let Some(next) = self.start.get_mut(slot + 1) {
                *next = u32::try_from(end + shift).unwrap_or(u32::MAX);
            }
            shift = moved;
            pending = first;
            if shift == 0 {
                return;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn map<W>(&self, convert: impl FnMut(V) -> W) -> Lines<I, W> {
        Lines {
            start: self.start.clone(),
            index: self.index.clone(),
            value: self.value.iter().copied().map(convert).collect(),
        }
    }

    pub(crate) fn count(&self) -> u32 {
        u32::try_from(self.start.len().saturating_sub(1)).unwrap_or(u32::MAX)
    }

    pub(crate) fn nonzeros(&self) -> usize {
        self.index.len()
    }

    pub(crate) fn length(&self, line: u32) -> Option<usize> {
        let slot = line as usize;
        let begin = *self.start.get(slot)?;
        let end = *self.start.get(slot.checked_add(1)?)?;

        end.checked_sub(begin).map(|length| length as usize)
    }

    pub(crate) fn push(&mut self, line: impl IntoIterator<Item = (I, V)>) {
        for (entry, coefficient) in line {
            self.index.push(entry);
            self.value.push(coefficient);
        }
        self.start
            .push(u32::try_from(self.index.len()).unwrap_or(u32::MAX));
    }

    pub(crate) fn line(&self, line: u32) -> Option<impl Iterator<Item = (I, V)> + Clone + '_> {
        let (index, value) = self.line_slices(line)?;

        Some(index.iter().copied().zip(value.iter().copied()))
    }

    pub(crate) fn line_slices(&self, line: u32) -> Option<(&[I], &[V])> {
        let slot = line as usize;
        let begin = *self.start.get(slot)? as usize;
        let end = *self.start.get(slot.checked_add(1)?)? as usize;
        let index = self.index.get(begin..end)?;
        let value = self.value.get(begin..end)?;

        Some((index, value))
    }
}

/// Bitset storage holding membership in slot order so draining runs linearly over set words.
pub(crate) mod bitmap {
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

        // Every slot held, in the direction's order, emptying the set as it goes.
        #[cfg(test)]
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
                        while *word != 0 {
                            each(at * Bitmap::BITS + word.trailing_zeros());
                            *word &= *word - 1;
                        }
                    }
                }
                reach::Direction::Backward => {
                    for (at, word) in words.rev() {
                        while *word != 0 {
                            let bit = Bitmap::BITS - 1 - word.leading_zeros();
                            each(at * Bitmap::BITS + bit);
                            *word &= !(1 << bit);
                        }
                    }
                }
            }
        }

        // Every slot held, in slot order; a slot `keep` refuses is removed.
        #[cfg(test)]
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
                    if !keep(at * Bitmap::BITS + bit) {
                        kept &= !(1 << bit);
                    }
                }
                if kept != orig {
                    *word = kept;
                }
            }
        }

        fn bit(slot: u32) -> u64 {
            1 << (slot % Bitmap::BITS)
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::factor::route as reach;
        use crate::sparse::bitmap;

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
    }
}
