//! Total dense lookup tables keyed by finite canonical enums.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

use milp_core::invariant;

/// Finite canonical enum mapping bijectively onto `0..Self::COUNT`.
pub trait EnumIndex: Copy + Eq + Ord {
    /// Total number of canonical variants.
    const COUNT: usize;

    /// Returns the dense canonical index in `0..Self::COUNT`.
    fn index(self) -> usize;
}

/// Fixed-size array table indexed by a finite [`EnumIndex`] key.
pub struct EnumTable<K, V, const N: usize> {
    values: [V; N],
    _marker: PhantomData<fn(K) -> K>,
}

impl<K: EnumIndex, V, const N: usize> EnumTable<K, V, N> {
    /// Constructs a table directly from an array in canonical [`EnumIndex`] order.
    #[must_use]
    pub const fn new(values: [V; N]) -> Self {
        const {
            assert!(
                K::COUNT == N,
                "EnumTable length must match EnumIndex::COUNT"
            );
        }
        Self {
            values,
            _marker: PhantomData,
        }
    }

    /// Constructs a table by invoking `f` for each dense index `0..N` in order.
    #[must_use]
    pub fn from_fn(f: impl FnMut(usize) -> V) -> Self {
        const {
            assert!(
                K::COUNT == N,
                "EnumTable length must match EnumIndex::COUNT"
            );
        }
        Self {
            values: std::array::from_fn(f),
            _marker: PhantomData,
        }
    }

    /// Looks up the immutable slot associated with `key`.
    pub fn get(&self, key: K) -> Result<&V, invariant::Error> {
        self.values
            .get(key.index())
            .ok_or_else(|| invariant::Error::new(&"enum_table::index_out_of_bounds"))
    }

    /// Looks up the mutable slot associated with `key`.
    pub fn get_mut(&mut self, key: K) -> Result<&mut V, invariant::Error> {
        self.values
            .get_mut(key.index())
            .ok_or_else(|| invariant::Error::new(&"enum_table::index_out_of_bounds"))
    }

    /// Iterates immutably over all entries in canonical index order.
    pub fn iter(&self) -> impl Iterator<Item = &V> {
        self.values.iter()
    }

    /// Iterates mutably over all entries in canonical index order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.values.iter_mut()
    }
}

impl<K, V: Clone, const N: usize> Clone for EnumTable<K, V, N> {
    fn clone(&self) -> Self {
        Self {
            values: self.values.clone(),
            _marker: PhantomData,
        }
    }
}

impl<K, V: Copy, const N: usize> Copy for EnumTable<K, V, N> {}

impl<K, V: fmt::Debug, const N: usize> fmt::Debug for EnumTable<K, V, N> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EnumTable")
            .field("values", &self.values)
            .finish()
    }
}

impl<K, V: PartialEq, const N: usize> PartialEq for EnumTable<K, V, N> {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

impl<K, V: Eq, const N: usize> Eq for EnumTable<K, V, N> {}

impl<K, V: Hash, const N: usize> Hash for EnumTable<K, V, N> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.values.hash(state);
    }
}

impl<K: EnumIndex, V: Default, const N: usize> Default for EnumTable<K, V, N> {
    fn default() -> Self {
        Self::from_fn(|_| V::default())
    }
}

#[cfg(test)]
mod tests {

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum Sample {
        First,
        Second,
        Third,
    }

    impl super::EnumIndex for Sample {
        const COUNT: usize = 3;

        fn index(self) -> usize {
            match self {
                Self::First => 0,
                Self::Second => 1,
                Self::Third => 2,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct OutOfBounds;

    impl PartialOrd for OutOfBounds {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    impl Ord for OutOfBounds {
        fn cmp(&self, _other: &Self) -> std::cmp::Ordering {
            std::cmp::Ordering::Equal
        }
    }

    impl super::EnumIndex for OutOfBounds {
        const COUNT: usize = 2;

        fn index(self) -> usize {
            5
        }
    }

    #[test]
    fn new_from_fn_get_mut_and_iter_follow_canonical_order() {
        let mut table = super::EnumTable::<Sample, u32, 3>::new([10, 20, 30]);
        assert_eq!(table.get(Sample::First).ok(), Some(&10));
        assert_eq!(table.get(Sample::Second).ok(), Some(&20));
        assert_eq!(table.get(Sample::Third).ok(), Some(&30));

        if let Ok(slot) = table.get_mut(Sample::Second) {
            *slot = 99;
        }
        for value in table.iter_mut() {
            *value += 1;
        }
        let collected: Vec<u32> = table.iter().copied().collect();
        assert_eq!(collected, vec![11, 100, 31]);

        let built = super::EnumTable::<Sample, usize, 3>::from_fn(|i| i * 3);
        assert_eq!(built.iter().copied().collect::<Vec<_>>(), vec![0, 3, 6]);
        assert_eq!(
            super::EnumTable::<Sample, u32, 3>::default()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![0, 0, 0]
        );
    }

    #[test]
    fn out_of_range_index_returns_invariant_error() {
        let mut table = super::EnumTable::<OutOfBounds, u32, 2>::new([1, 2]);
        assert!(table.get(OutOfBounds).is_err());
        assert!(table.get_mut(OutOfBounds).is_err());
    }
}
