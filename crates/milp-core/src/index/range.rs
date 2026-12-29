//! Allocation-free typed iterator over a half-open range of [`Key`] values.

use std::iter::FusedIterator;
use std::marker::PhantomData;

use super::Key;

/// Half-open range `start..end` yielding strongly typed [`Key`]s without `usize -> u32` casts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyRange<K> {
    start: u32,
    end: u32,
    marker: PhantomData<fn() -> K>,
}

impl<K> KeyRange<K> {
    /// Constructs a half-open key range `[start, end)` (empty when `start >= end`).
    #[must_use]
    pub const fn new(start: u32, end: u32) -> Self {
        let clamped_end = if end < start { start } else { end };
        Self {
            start,
            end: clamped_end,
            marker: PhantomData,
        }
    }

    /// Returns the number of keys remaining in this range.
    #[must_use]
    pub const fn len(&self) -> usize {
        let diff = self.end.saturating_sub(self.start);
        #[cfg(target_pointer_width = "64")]
        {
            let [b0, b1, b2, b3] = diff.to_le_bytes();
            usize::from_le_bytes([b0, b1, b2, b3, 0, 0, 0, 0])
        }
        #[cfg(target_pointer_width = "32")]
        {
            usize::from_le_bytes(diff.to_le_bytes())
        }
    }

    /// Returns `true` when no keys remain.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }
}

impl<K: Key> Iterator for KeyRange<K> {
    type Item = K;

    #[inline]
    fn next(&mut self) -> Option<K> {
        if self.start >= self.end {
            return None;
        }
        let current = self.start;
        self.start = current.saturating_add(1);
        Some(K::from_index(current))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.len();
        (rem, Some(rem))
    }
}

impl<K: Key> DoubleEndedIterator for KeyRange<K> {
    #[inline]
    fn next_back(&mut self) -> Option<K> {
        if self.start >= self.end {
            return None;
        }
        let next_end = self.end.saturating_sub(1);
        self.end = next_end;
        Some(K::from_index(next_end))
    }
}

impl<K: Key> ExactSizeIterator for KeyRange<K> {}

impl<K: Key> FusedIterator for KeyRange<K> {}
