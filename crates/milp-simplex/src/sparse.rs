//! Compressed sparse line storage (`Lines`), dense bitmaps (`bitmap`), and scattered workspace
//! accumulators (`scattered`) backing the simplex constraint matrix and factorizations.

pub(crate) mod bitmap;
pub(crate) mod scattered;

use milp_core::index;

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

#[cfg(test)]
mod tests {

    impl<I: Clone, V: Copy> super::Lines<I, V> {
        pub(crate) fn map<W>(&self, convert: impl FnMut(V) -> W) -> super::Lines<I, W> {
            super::Lines {
                start: self.start.clone(),
                index: self.index.clone(),
                value: self.value.iter().copied().map(convert).collect(),
            }
        }
    }
}
