//! Compressed sparse variable-indexed propagation watch lists.

/// Flat contiguous adjacency storage holding one slice of items per zero-based slot.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WatchLists<T> {
    starts: Vec<usize>,
    items: Vec<T>,
}

impl<T: Copy + Default> WatchLists<T> {
    /// Builds flat slot lists of capacity `width` from a two-pass `(slot, item)` iterator
    /// factory. Entries with `slot >= width` are ignored.
    pub fn build<I: Iterator<Item = (usize, T)>>(width: usize, pairs: impl Fn() -> I) -> Self {
        let mut counts = vec![0_usize; width];
        for (slot, _) in pairs() {
            if let Some(count) = counts.get_mut(slot) {
                *count = count.saturating_add(1);
            }
        }
        let mut starts = Vec::with_capacity(width.saturating_add(1));
        starts.push(0);
        let mut sum = 0_usize;
        for &count in &counts {
            sum = sum.saturating_add(count);
            starts.push(sum);
        }
        let mut next = starts.clone();
        let mut items = vec![T::default(); sum];
        for (slot, item) in pairs() {
            if let Some(pos) = next.get_mut(slot) {
                if let Some(dst) = items.get_mut(*pos) {
                    *dst = item;
                }
                *pos = pos.saturating_add(1);
            }
        }

        Self { starts, items }
    }

    /// Returns the slice stored for `slot`, or an empty slice if out of range.
    #[must_use]
    pub fn get(&self, slot: usize) -> &[T] {
        let (Some(&start), Some(&end)) = (
            self.starts.get(slot),
            self.starts.get(slot.saturating_add(1)),
        ) else {
            return &[];
        };

        self.items.get(start..end).unwrap_or(&[])
    }

    /// Returns the number of slots in this container.
    #[must_use]
    pub fn width(&self) -> usize {
        self.starts.len().saturating_sub(1)
    }

    /// Returns total entries stored across all slots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` when no items are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}
