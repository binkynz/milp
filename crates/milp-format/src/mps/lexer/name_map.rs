//! Open-addressed deterministic name index for the MPS reader.

pub(crate) struct NameMap<'a> {
    slots: Vec<u32>,
    entries: Vec<(&'a str, usize)>,
}

impl<'a> NameMap<'a> {
    pub(crate) fn new() -> NameMap<'a> {
        NameMap {
            slots: Vec::new(),
            entries: Vec::new(),
        }
    }

    #[inline]
    fn hash(name: &str) -> usize {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &b in name.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        (h ^ (h >> 32)) as usize
    }

    #[inline]
    pub(crate) fn get(&self, name: &str) -> Option<&usize> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut pos = Self::hash(name) & mask;
        loop {
            let slot = *self.slots.get(pos)?;
            if slot == 0 {
                return None;
            }
            let idx = (slot - 1) as usize;
            let (key, value) = self.entries.get(idx)?;
            if *key == name {
                return Some(value);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn contains_key(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    pub(crate) fn insert(&mut self, name: &'a str, value: usize) -> Option<u32> {
        if self.slots.is_empty() || (self.entries.len() + 1) * 2 > self.slots.len() {
            let next_cap = self.slots.len().checked_mul(2)?.max(16);
            self.rehash(next_cap)?;
        }
        let mask = self.slots.len() - 1;
        let mut pos = Self::hash(name) & mask;
        loop {
            let slot = *self.slots.get(pos)?;
            if slot == 0 {
                let entry_id = u32::try_from(self.entries.len()).ok()?;
                let stored_slot = entry_id.checked_add(1)?;
                self.entries.push((name, value));
                if let Some(dst) = self.slots.get_mut(pos) {
                    *dst = stored_slot;
                }
                return Some(entry_id);
            }
            let idx = (slot - 1) as usize;
            if let Some((key, stored)) = self.entries.get_mut(idx)
                && *key == name
            {
                *stored = value;
                return Some(slot - 1);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn rehash(&mut self, cap: usize) -> Option<()> {
        if cap == 0 || !cap.is_power_of_two() || cap < self.entries.len() {
            return None;
        }
        if self.entries.len().checked_sub(1).is_some_and(|last| {
            u32::try_from(last)
                .ok()
                .and_then(|v| v.checked_add(1))
                .is_none()
        }) {
            return None;
        }
        self.slots.clear();
        self.slots.resize(cap, 0);
        let mask = cap - 1;
        for (idx, (key, _)) in self.entries.iter().enumerate() {
            let stored_slot = u32::try_from(idx).ok()?.checked_add(1)?;
            let mut pos = Self::hash(key) & mask;
            while let Some(&slot) = self.slots.get(pos) {
                if slot == 0 {
                    if let Some(dst) = self.slots.get_mut(pos) {
                        *dst = stored_slot;
                    }
                    break;
                }
                pos = (pos + 1) & mask;
            }
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn rehash_grows_and_preserves_entries() {
        let mut map = super::NameMap::new();
        let keys: Vec<String> = (0..64).map(|i| format!("c{i}")).collect();
        for (idx, key) in keys.iter().enumerate() {
            assert_eq!(map.insert(key, idx), Some(u32::try_from(idx).unwrap()));
        }
        for (idx, key) in keys.iter().enumerate() {
            assert!(map.contains_key(key));
            assert_eq!(map.get(key), Some(&idx));
        }
        // Updating an existing entry returns its original id.
        assert_eq!(map.insert("c7", 999), Some(7));
        assert_eq!(map.get("c7"), Some(&999));
    }

    #[test]
    fn rehash_rejects_invalid_capacity_without_clearing_slots() {
        let mut map = super::NameMap::new();
        let keys: Vec<String> = (0..10).map(|i| format!("r{i}")).collect();
        for (idx, key) in keys.iter().enumerate() {
            assert!(map.insert(key, idx).is_some());
        }
        assert_eq!(map.rehash(0), None);
        assert_eq!(map.rehash(12), None);
        assert_eq!(map.rehash(8), None);
        for (idx, key) in keys.iter().enumerate() {
            assert_eq!(map.get(key), Some(&idx));
        }
    }
}
