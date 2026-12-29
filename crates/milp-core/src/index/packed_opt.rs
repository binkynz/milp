//! Compact 4-byte sentinel-encoded optional [`Key`].

use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

use super::{CapacityError, Key, TableKind, u32_to_usize};

const SENTINEL: u32 = u32::MAX;

/// Compact 4-byte `Option<K>` encoding absent entries as `u32::MAX`.
///
/// Keys with raw index `u32::MAX` are rejected by [`PackedOpt::some`] and
/// [`TryFrom<Option<K>>`] so absent and present states can never alias.
#[repr(transparent)]
pub struct PackedOpt<K>(u32, PhantomData<fn() -> K>);

impl<K> PackedOpt<K> {
    /// Absent value sentinel.
    pub const NONE: Self = Self(SENTINEL, PhantomData);

    /// Returns `true` when no key is stored.
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == SENTINEL
    }

    /// Returns `true` when a key is stored.
    #[must_use]
    pub const fn is_some(self) -> bool {
        self.0 != SENTINEL
    }
}

impl<K: Key> PackedOpt<K> {
    /// Encodes `key`, returning `None` if `key.get() == u32::MAX`.
    #[must_use]
    pub fn some(key: K) -> Option<Self> {
        let raw = key.get();
        if raw == SENTINEL {
            None
        } else {
            Some(Self(raw, PhantomData))
        }
    }

    /// Decodes the stored key, or `None` when absent.
    #[must_use]
    pub fn get(&self) -> Option<K> {
        if self.0 == SENTINEL {
            None
        } else {
            Some(K::from_index(self.0))
        }
    }

    /// Removes and returns the stored key, replacing `self` with [`Self::NONE`].
    pub fn take(&mut self) -> Option<K> {
        let out = self.get();
        *self = Self::NONE;
        out
    }
}

impl<K> Default for PackedOpt<K> {
    fn default() -> Self {
        Self::NONE
    }
}

impl<K> Clone for PackedOpt<K> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<K> Copy for PackedOpt<K> {}

impl<K> PartialEq for PackedOpt<K> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<K> Eq for PackedOpt<K> {}

impl<K> Hash for PackedOpt<K> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl<K> fmt::Debug for PackedOpt<K> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == SENTINEL {
            formatter.write_str("None")
        } else {
            formatter.debug_tuple("Some").field(&self.0).finish()
        }
    }
}

impl<K: Key> TryFrom<Option<K>> for PackedOpt<K> {
    type Error = CapacityError;

    fn try_from(value: Option<K>) -> Result<Self, Self::Error> {
        match value {
            None => Ok(Self::NONE),
            Some(key) => Self::some(key).ok_or_else(|| {
                CapacityError::u32_overflow(TableKind::IndexTable, u32_to_usize(SENTINEL))
            }),
        }
    }
}
