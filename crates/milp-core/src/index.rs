//! Dense typed-key tables (`index::Key` and `index::Vec`).

use std::marker::PhantomData;

use crate::invariant;

/// A dense identifier that indexes an [`index::Vec`](Vec) by its zero-based slot.
pub trait Key: Copy {
    /// Returns the zero-based slot index.
    fn slot(self) -> usize;

    /// Constructs a key from a zero-based `u32` slot index.
    fn from_slot(slot: u32) -> Self;
}

/// A dense table keyed by a typed [`Key`] in slot order.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Vec<I, T> {
    values: std::vec::Vec<T>,
    key: PhantomData<fn(I)>,
}

// Copying into an existing vector reuses its allocation, which a hot start's copy back relies on.
impl<I, T: Clone> Clone for Vec<I, T> {
    fn clone(&self) -> Vec<I, T> {
        Vec {
            values: self.values.clone(),
            key: PhantomData,
        }
    }

    fn clone_from(&mut self, source: &Vec<I, T>) {
        self.values.clone_from(&source.values);
    }
}

impl<I: Key, T> Vec<I, T> {
    /// Creates an empty dense table.
    pub fn new() -> Vec<I, T> {
        Vec {
            values: std::vec::Vec::new(),
            key: PhantomData,
        }
    }

    /// Creates an empty dense table preallocated for at least `capacity` entries.
    pub fn with_capacity(capacity: usize) -> Vec<I, T> {
        Vec {
            values: std::vec::Vec::with_capacity(capacity),
            key: PhantomData,
        }
    }

    /// Looks up the entry at `key`, or `None` if out of range.
    pub fn get(&self, key: I) -> Option<&T> {
        self.values.get(key.slot())
    }

    /// Returns a mutable reference to the entry at `key`, or `None` if out of range.
    pub fn get_mut(&mut self, key: I) -> Option<&mut T> {
        self.values.get_mut(key.slot())
    }

    /// Looks up the entry at `key`, returning an [`invariant::Error`] if out of range.
    pub fn get_checked(&self, key: I) -> Result<&T, invariant::Error> {
        self.values
            .get(key.slot())
            .ok_or_else(|| invariant::Error::new(&"index::Vec::get_checked"))
    }

    /// Returns a mutable reference to the entry at `key`, returning an [`invariant::Error`] if
    /// out of range.
    pub fn get_checked_mut(&mut self, key: I) -> Result<&mut T, invariant::Error> {
        self.values
            .get_mut(key.slot())
            .ok_or_else(|| invariant::Error::new(&"index::Vec::get_checked_mut"))
    }

    /// Returns the number of stored entries as `usize`.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` when the table holds no entries.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Returns the number of stored entries, saturating at `u32::MAX`.
    pub fn count(&self) -> u32 {
        u32::try_from(self.values.len()).unwrap_or(u32::MAX)
    }

    /// Returns the next slot index if it still fits in `u32`.
    pub fn next(&self) -> Option<u32> {
        u32::try_from(self.values.len()).ok()
    }

    /// Iterates over `(key, &value)` pairs in slot order.
    pub fn iter(&self) -> impl Iterator<Item = (I, &T)> + '_ {
        (0_u32..)
            .zip(self.values.iter())
            .map(|(slot, value)| (I::from_slot(slot), value))
    }

    /// Iterates mutably over `(key, &mut value)` pairs in slot order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (I, &mut T)> + '_ {
        (0_u32..)
            .zip(self.values.iter_mut())
            .map(|(slot, value)| (I::from_slot(slot), value))
    }

    /// Returns the underlying dense slice in slot order.
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// Returns a mutable view of the underlying dense slice in slot order.
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }

    /// Clears all stored entries while preserving allocated capacity.
    pub fn clear(&mut self) {
        self.values.clear();
    }

    /// Replaces the table with `count` clones of `value`, reusing existing capacity.
    pub fn fill(&mut self, count: u32, value: T)
    where
        T: Clone,
    {
        self.values.clear();
        self.values.resize(count as usize, value);
    }

    /// Appends `value` at the next slot and returns its key.
    pub fn push(&mut self, value: T) -> I {
        let key = I::from_slot(self.count());

        self.values.push(value);
        key
    }

    /// Releases excess capacity held by the backing vector.
    pub fn shrink_to_fit(&mut self) {
        self.values.shrink_to_fit();
    }
}

impl<I, T> FromIterator<T> for Vec<I, T> {
    fn from_iter<V: IntoIterator<Item = T>>(values: V) -> Vec<I, T> {
        Vec {
            values: values.into_iter().collect(),
            key: PhantomData,
        }
    }
}

impl<I: Key, T> Default for Vec<I, T> {
    fn default() -> Vec<I, T> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use crate::index;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Slot(u32);

    impl index::Key for Slot {
        fn slot(self) -> usize {
            usize::try_from(self.0).unwrap_or(usize::MAX)
        }

        fn from_slot(slot: u32) -> Self {
            Slot(slot)
        }
    }

    #[test]
    fn dense_table_tracks_keys_iterations_and_fills() {
        let mut table: index::Vec<Slot, i64> = index::Vec::with_capacity(4);
        assert!(table.is_empty());
        assert_eq!(table.len(), 0);
        assert_eq!(table.next(), Some(0));

        let k0 = table.push(10);
        let k1 = table.push(20);
        assert_eq!(k0, Slot(0));
        assert_eq!(k1, Slot(1));
        assert_eq!(table.get(k1), Some(&20));
        assert_eq!(table.get_checked(k1), Ok(&20));
        assert!(table.get_checked(Slot(9)).is_err());
        if let Ok(entry) = table.get_checked_mut(k0) {
            *entry = 11;
        }
        assert_eq!(table.get_checked(k0), Ok(&11));
        assert!(table.get_checked_mut(Slot(9)).is_err());
        if let Ok(entry) = table.get_checked_mut(k0) {
            *entry = 10;
        }

        for (k, v) in table.iter_mut() {
            *v += i64::from(k.0);
        }
        assert_eq!(table.values(), &[10, 21]);

        table.fill(3, 7);
        assert_eq!(table.len(), 3);
        assert_eq!(
            table.iter().collect::<std::vec::Vec<_>>(),
            vec![(Slot(0), &7), (Slot(1), &7), (Slot(2), &7)]
        );

        table.clear();
        assert!(table.is_empty());
    }
}
