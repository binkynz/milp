//! Dense bitset keyed by a sealed [`Key`] with zero-allocation set-bit iteration.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

use super::{Key, u32_to_usize};

/// Dense bitset storing one flag per key in `0..len`.
pub struct BitSet<K> {
    words: Vec<u64>,
    bits: u32,
    marker: PhantomData<fn(K)>,
}

impl<K> Clone for BitSet<K> {
    fn clone(&self) -> Self {
        Self {
            words: self.words.clone(),
            bits: self.bits,
            marker: PhantomData,
        }
    }
}

impl<K> fmt::Debug for BitSet<K> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BitSet")
            .field("bits", &self.bits)
            .field("count_ones", &self.count_ones())
            .finish_non_exhaustive()
    }
}

impl<K> PartialEq for BitSet<K> {
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits && self.words == other.words
    }
}

impl<K> Eq for BitSet<K> {}

impl<K> Hash for BitSet<K> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.bits.hash(state);
        self.words.hash(state);
    }
}

impl<K: Key> Default for BitSet<K> {
    fn default() -> Self {
        Self::new(0)
    }
}

impl<K> BitSet<K> {
    /// Returns the number of bits tracked by this bitset.
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.bits
    }

    /// Returns `true` when this bitset tracks zero bits.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.bits == 0
    }

    /// Returns the number of set bits.
    #[must_use]
    pub fn count_ones(&self) -> u32 {
        self.words.iter().map(|word| word.count_ones()).sum()
    }

    /// Clears every bit while keeping allocated capacity.
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Counts bits set in both `self` and `other`.
    #[must_use]
    pub fn intersection_count(&self, other: &Self) -> u32 {
        self.words
            .iter()
            .zip(&other.words)
            .map(|(&a, &b)| (a & b).count_ones())
            .sum()
    }

    /// Sets every bit in `self` that is set in `other`, preserving `self.len()` and clear tail
    /// padding bits.
    pub fn union_with(&mut self, other: &Self) {
        for (dst, &src) in self.words.iter_mut().zip(&other.words) {
            *dst |= src;
        }
        self.mask_tail();
    }

    fn mask_tail(&mut self) {
        let remainder = self.bits % 64;
        if remainder != 0
            && let Some(last) = self.words.last_mut()
        {
            *last &= (1_u64 << remainder) - 1;
        }
    }
}

impl<K: Key> BitSet<K> {
    /// Creates a bitset covering keys `0..bit_count` with all bits cleared.
    #[must_use]
    pub fn new(bit_count: u32) -> Self {
        let word_count = u32_to_usize(bit_count.div_ceil(64));
        Self {
            words: vec![0; word_count],
            bits: bit_count,
            marker: PhantomData,
        }
    }

    /// Returns `true` if `key` is within range and currently set.
    #[must_use]
    pub fn contains(&self, key: K) -> bool {
        let slot = key.get();
        if slot >= self.bits {
            return false;
        }
        let word_idx = u32_to_usize(slot / 64);
        let bit = slot % 64;
        self.words
            .get(word_idx)
            .is_some_and(|word| (word & (1_u64 << bit)) != 0)
    }

    /// Sets `key` and returns `true` if it was newly inserted.
    ///
    /// Returns `false` if `key` is out of range or was already set.
    pub fn insert(&mut self, key: K) -> bool {
        let slot = key.get();
        if slot >= self.bits {
            return false;
        }
        let word_idx = u32_to_usize(slot / 64);
        let mask = 1_u64 << (slot % 64);
        let Some(word) = self.words.get_mut(word_idx) else {
            return false;
        };
        let was_unset = (*word & mask) == 0;
        *word |= mask;
        was_unset
    }

    /// Clears `key` and returns `true` if it was previously set.
    pub fn remove(&mut self, key: K) -> bool {
        let slot = key.get();
        if slot >= self.bits {
            return false;
        }
        let word_idx = u32_to_usize(slot / 64);
        let mask = 1_u64 << (slot % 64);
        let Some(word) = self.words.get_mut(word_idx) else {
            return false;
        };
        let was_set = (*word & mask) != 0;
        *word &= !mask;
        was_set
    }

    /// Sets every bit in `0..self.len()`, keeping trailing padding bits clear.
    pub fn fill_all(&mut self) {
        self.words.fill(u64::MAX);
        self.mask_tail();
    }

    /// Resizes the bitset to cover `0..bit_count`, clearing any newly added or truncated bits.
    pub fn resize(&mut self, bit_count: u32) {
        let word_count = u32_to_usize(bit_count.div_ceil(64));
        self.words.resize(word_count, 0);
        self.bits = bit_count;
        self.mask_tail();
    }

    /// Iterates over all set keys in ascending order.
    pub fn iter(&self) -> impl Iterator<Item = K> + '_ {
        (0_u32..)
            .zip(self.words.iter())
            .flat_map(|(word_idx, &word)| {
                let mut mask = word;
                std::iter::from_fn(move || {
                    if mask == 0 {
                        return None;
                    }
                    let bit = mask.trailing_zeros();
                    mask &= mask - 1;
                    Some(K::from_index(word_idx * 64 + bit))
                })
            })
    }
}
