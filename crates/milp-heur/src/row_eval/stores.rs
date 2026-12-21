//! Dense swap-remove index set and constraint evaluation stores backing
//! [`super::IncrementalRows`].

/// Dense `O(1)` insert/remove/contains index set over `0..universe`.
#[derive(Clone, Debug, Default)]
pub(crate) struct IndexedSet {
    items: Vec<usize>,
    pos: Vec<Option<usize>>,
}

impl IndexedSet {
    /// Creates an empty set able to track indices in `0..universe`.
    #[must_use]
    pub(crate) fn with_universe(universe: usize) -> Self {
        Self {
            items: Vec::new(),
            pos: vec![None; universe],
        }
    }

    /// Inserts `slot` in `O(1)` if absent and within universe bounds.
    pub(crate) fn insert(&mut self, slot: usize) {
        let Some(entry) = self.pos.get_mut(slot) else {
            return;
        };
        if entry.is_none() {
            *entry = Some(self.items.len());
            self.items.push(slot);
        }
    }

    /// Removes `slot` in `O(1)` via swap-remove if present.
    pub(crate) fn remove(&mut self, slot: usize) {
        let Some(idx) = self.pos.get(slot).copied().flatten() else {
            return;
        };
        if let Some(last) = self.items.last().copied() {
            if let Some(target) = self.items.get_mut(idx) {
                *target = last;
            }
            if let Some(last_pos) = self.pos.get_mut(last) {
                *last_pos = Some(idx);
            }
        }
        let _ = self.items.pop();
        if let Some(entry) = self.pos.get_mut(slot) {
            *entry = None;
        }
    }

    /// Sets membership of `slot` to `present` in `O(1)`.
    pub(crate) fn set(&mut self, slot: usize, present: bool) {
        if present {
            self.insert(slot);
        } else {
            self.remove(slot);
        }
    }

    /// Returns the number of active elements.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns the dense slice of active indices.
    #[must_use]
    pub(crate) fn as_slice(&self) -> &[usize] {
        &self.items
    }
}

/// Exact activity, overflow, range, and violated-set storage for linear rows.
#[derive(Clone, Debug)]
pub(crate) struct LinearEvalStore {
    pub(super) active: Vec<bool>,
    pub(super) acts: Vec<i128>,
    pub(crate) overflowed: Vec<bool>,
    pub(super) ranges: Vec<(Option<i128>, Option<i128>)>,
    pub(crate) violated: IndexedSet,
}

/// Exact activity, overflow, widened range, literal state, and violated-set
/// storage for indicator constraints.
#[derive(Clone, Debug)]
pub(super) struct IndicatorEvalStore {
    pub(super) active: Vec<bool>,
    pub(super) acts: Vec<i128>,
    pub(super) overflowed: Vec<bool>,
    pub(super) can_ranges: Vec<(Option<i128>, Option<i128>)>,
    pub(super) must_ranges: Vec<Option<(Option<i128>, Option<i128>)>>,
    pub(super) lit_active: Vec<bool>,
    pub(super) violated: IndexedSet,
}

/// Active one-count and violated-set storage for cardinality constraints.
#[derive(Clone, Debug)]
pub(super) struct CardEvalStore {
    pub(super) ones: Vec<i128>,
    pub(super) violated: IndexedSet,
}
