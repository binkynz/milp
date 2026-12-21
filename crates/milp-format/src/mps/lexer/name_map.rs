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

    pub(crate) fn insert(&mut self, name: &'a str, value: usize) {
        if self.slots.is_empty() || (self.entries.len() + 1) * 2 > self.slots.len() {
            let next_cap = (self.slots.len() * 2).max(16);
            self.rehash(next_cap);
        }
        let mask = self.slots.len() - 1;
        let mut pos = Self::hash(name) & mask;
        loop {
            let Some(&slot) = self.slots.get(pos) else {
                return;
            };
            if slot == 0 {
                let entry_id = u32::try_from(self.entries.len()).unwrap_or(u32::MAX - 1);
                self.entries.push((name, value));
                if let Some(dst) = self.slots.get_mut(pos) {
                    *dst = entry_id + 1;
                }
                return;
            }
            let idx = (slot - 1) as usize;
            if let Some((key, stored)) = self.entries.get_mut(idx)
                && *key == name
            {
                *stored = value;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn rehash(&mut self, cap: usize) {
        self.slots.clear();
        self.slots.resize(cap, 0);
        let mask = cap - 1;
        for (idx, (key, _)) in self.entries.iter().enumerate() {
            let mut pos = Self::hash(key) & mask;
            while let Some(&slot) = self.slots.get(pos) {
                if slot == 0 {
                    if let Some(dst) = self.slots.get_mut(pos) {
                        *dst = u32::try_from(idx).unwrap_or(u32::MAX - 1) + 1;
                    }
                    break;
                }
                pos = (pos + 1) & mask;
            }
        }
    }
}
