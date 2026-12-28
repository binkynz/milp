//! Dense packed bitset backed by `Vec<u64>` with [`milp_core::util::set_bits`] iteration.

use milp_core::index::Key;
use milp_core::util::{set_bits, u32_to_usize};

/// Fixed-or-resizable dense bitset supporting deterministic ascending set-bit traversal.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Bitmap {
    len: usize,
    words: Vec<u64>,
}

impl Bitmap {
    /// Creates a cleared bitmap covering indices `0..len`.
    #[must_use]
    pub fn new(len: usize) -> Bitmap {
        Bitmap {
            len,
            words: vec![0; len.div_ceil(64)],
        }
    }

    /// Returns the addressable bit length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the bitmap has zero addressable bits.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Resizes the bitmap to `len` bits, clearing newly exposed or truncated tail bits.
    pub fn resize(&mut self, len: usize) {
        self.len = len;
        self.words.resize(len.div_ceil(64), 0);
        let remainder = len % 64;
        if remainder != 0
            && let Some(last) = self.words.last_mut()
        {
            let mask = (1_u64 << remainder) - 1;
            *last &= mask;
        }
    }

    /// Clears every bit in the bitmap without shrinking storage.
    pub fn clear_all(&mut self) {
        self.words.fill(0);
    }

    /// Sets bit `index`, returning `true` if the bit transitioned from `0` to `1`.
    ///
    /// Out-of-bounds indices are ignored and return `false`.
    pub fn set(&mut self, index: usize) -> bool {
        if index >= self.len {
            return false;
        }
        let Some(word) = self.words.get_mut(index / 64) else {
            return false;
        };
        let mask = 1_u64 << (index % 64);
        let was_set = (*word & mask) != 0;
        *word |= mask;
        !was_set
    }

    /// Clears bit `index`, returning `true` if the bit transitioned from `1` to `0`.
    ///
    /// Out-of-bounds indices are ignored and return `false`.
    pub fn clear_bit(&mut self, index: usize) -> bool {
        if index >= self.len {
            return false;
        }
        let Some(word) = self.words.get_mut(index / 64) else {
            return false;
        };
        let mask = 1_u64 << (index % 64);
        let was_set = (*word & mask) != 0;
        *word &= !mask;
        was_set
    }

    /// Returns `true` when bit `index` is within range and set.
    #[must_use]
    pub fn contains(&self, index: usize) -> bool {
        if index >= self.len {
            return false;
        }
        let Some(&word) = self.words.get(index / 64) else {
            return false;
        };
        let mask = 1_u64 << (index % 64);
        (word & mask) != 0
    }

    /// Sets the bit indexed by typed key `key`.
    pub fn set_key<K: Key>(&mut self, key: K) -> bool {
        self.set(key.index())
    }

    /// Clears the bit indexed by typed key `key`.
    pub fn clear_key<K: Key>(&mut self, key: K) -> bool {
        self.clear_bit(key.index())
    }

    /// Returns `true` when the bit indexed by typed key `key` is set.
    #[must_use]
    pub fn contains_key<K: Key>(&self, key: K) -> bool {
        self.contains(key.index())
    }

    /// Returns the total number of set bits.
    #[must_use]
    pub fn count_ones(&self) -> usize {
        self.words
            .iter()
            .map(|&word| u32_to_usize(word.count_ones()))
            .sum()
    }

    /// Returns `true` when no bits are set.
    #[must_use]
    pub fn is_all_zero(&self) -> bool {
        self.words.iter().all(|&word| word == 0)
    }

    /// Iterates over all set bit indices in ascending order via [`set_bits`].
    pub fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words
            .iter()
            .copied()
            .enumerate()
            .flat_map(|(word_idx, word)| {
                let base = word_idx.saturating_mul(64);
                set_bits(word).map(move |bit| base.saturating_add(bit))
            })
    }

    /// Iterates over all set bits converted to typed key `K` in ascending order.
    pub fn iter_keys<K: Key>(&self) -> impl Iterator<Item = K> + '_ {
        self.iter_ones()
            .filter_map(|index| u32::try_from(index).ok().map(K::from_index))
    }
}
