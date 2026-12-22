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
        Self::hash_bytes(name.as_bytes())
    }

    #[inline]
    fn hash_bytes(bytes: &[u8]) -> usize {
        const MUL: u64 = 0x517c_c1b7_2722_0a95;
        let len = bytes.len();
        let mut h = if len <= 8 {
            let word = match len {
                0 => 0,
                1..=3 => {
                    let b0 = u64::from(bytes.first().copied().unwrap_or(0));
                    let b1 = u64::from(bytes.get(len / 2).copied().unwrap_or(0));
                    let b2 = u64::from(bytes.last().copied().unwrap_or(0));
                    b0 | (b1 << 8) | (b2 << 16)
                }
                4..=7 => {
                    let lo = bytes.first_chunk::<4>().copied().unwrap_or([0; 4]);
                    let hi = bytes.last_chunk::<4>().copied().unwrap_or([0; 4]);
                    u64::from(u32::from_be_bytes(lo)) | (u64::from(u32::from_be_bytes(hi)) << 32)
                }
                _ => u64::from_be_bytes(bytes.first_chunk::<8>().copied().unwrap_or([0; 8])),
            };
            word ^ (len as u64)
        } else {
            let mut acc = 0xcbf2_9ce4_8422_2325_u64 ^ (len as u64);
            let mut rest = bytes;
            while let Some((chunk, tail)) = rest.split_first_chunk::<8>() {
                acc = (acc.rotate_left(5) ^ u64::from_be_bytes(*chunk)).wrapping_mul(MUL);
                rest = tail;
            }
            if !rest.is_empty()
                && let Some(tail) = bytes.last_chunk::<8>()
            {
                acc = (acc.rotate_left(5) ^ u64::from_be_bytes(*tail)).wrapping_mul(MUL);
            }
            acc
        };
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h as usize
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

    /// Looks up `name` in a single probe, inserting `(name, next_value)` if absent.
    ///
    /// Returns `Some((stored_value, inserted))`, or `None` on table overflow.
    #[inline]
    pub(crate) fn lookup_or_insert(
        &mut self,
        name: &'a str,
        next_value: usize,
    ) -> Option<(usize, bool)> {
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
                self.entries.push((name, next_value));
                if let Some(dst) = self.slots.get_mut(pos) {
                    *dst = stored_slot;
                }
                return Some((next_value, true));
            }
            let idx = (slot - 1) as usize;
            if let Some((key, stored)) = self.entries.get(idx)
                && *key == name
            {
                return Some((*stored, false));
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
    fn insert_or_update<'a>(
        map: &mut super::NameMap<'a>,
        name: &'a str,
        value: usize,
    ) -> Option<u32> {
        if map.slots.is_empty() || (map.entries.len() + 1) * 2 > map.slots.len() {
            let next_cap = map.slots.len().checked_mul(2)?.max(16);
            map.rehash(next_cap)?;
        }
        let mask = map.slots.len() - 1;
        let mut pos = super::NameMap::hash(name) & mask;
        loop {
            let slot = *map.slots.get(pos)?;
            if slot == 0 {
                let entry_id = u32::try_from(map.entries.len()).ok()?;
                let stored_slot = entry_id.checked_add(1)?;
                map.entries.push((name, value));
                if let Some(dst) = map.slots.get_mut(pos) {
                    *dst = stored_slot;
                }
                return Some(entry_id);
            }
            let idx = (slot - 1) as usize;
            if let Some((key, stored)) = map.entries.get_mut(idx)
                && *key == name
            {
                *stored = value;
                return Some(slot - 1);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[test]
    fn rehash_grows_and_preserves_entries() {
        let mut map = super::NameMap::new();
        let keys: Vec<String> = (0..64).map(|i| format!("c{i}")).collect();
        for (idx, key) in keys.iter().enumerate() {
            assert_eq!(
                insert_or_update(&mut map, key, idx),
                Some(u32::try_from(idx).unwrap())
            );
        }
        for (idx, key) in keys.iter().enumerate() {
            assert!(map.contains_key(key));
            assert_eq!(map.get(key), Some(&idx));
        }
        // Updating an existing entry returns its original id.
        assert_eq!(insert_or_update(&mut map, "c7", 999), Some(7));
        assert_eq!(map.get("c7"), Some(&999));
    }

    #[test]
    fn lookup_or_insert_is_single_probe_and_preserves_existing() {
        let mut map = super::NameMap::new();
        let keys: Vec<String> = (0..64)
            .map(|i| format!("CAPACITY_CONSTRAINT_ROW_{i:05}"))
            .collect();
        for (idx, key) in keys.iter().enumerate() {
            assert_eq!(map.lookup_or_insert(key, idx), Some((idx, true)));
        }
        for (idx, key) in keys.iter().enumerate() {
            assert_eq!(map.lookup_or_insert(key, idx + 1000), Some((idx, false)));
            assert_eq!(map.get(key), Some(&idx));
        }
    }

    #[test]
    fn rehash_rejects_invalid_capacity_without_clearing_slots() {
        let mut map = super::NameMap::new();
        let keys: Vec<String> = (0..10).map(|i| format!("r{i}")).collect();
        for (idx, key) in keys.iter().enumerate() {
            assert!(insert_or_update(&mut map, key, idx).is_some());
        }
        assert_eq!(map.rehash(0), None);
        assert_eq!(map.rehash(12), None);
        assert_eq!(map.rehash(8), None);
        for (idx, key) in keys.iter().enumerate() {
            assert_eq!(map.get(key), Some(&idx));
        }
    }
}
