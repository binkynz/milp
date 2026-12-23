//! Direction-ordered bitset queue with optional two-level summary bitmap.

use crate::session;

impl super::Queue {
    const BITS: u32 = u64::BITS;
    // Engage the 2-level summary only once the flat bitset reaches 8 KiB (65,536 slots).
    const SUMMARY_MIN_WORDS: usize = 1024;

    pub(crate) fn new() -> super::Queue {
        super::Queue {
            words: Vec::new(),
            summary: Vec::new(),
            index: super::QueueIndex::Flat,
            active_len: 0,
            min_word: usize::MAX,
            max_word: 0,
            cursor: 0,
            started: false,
            last: None,
        }
    }

    // The words a queue of `slots` slots reads in a full pass.
    pub(crate) fn words(slots: u32) -> u64 {
        u64::from(slots.div_ceil(super::Queue::BITS))
    }

    pub(crate) fn open(&mut self, slots: u32) {
        if self.min_word <= self.max_word {
            let _ = self.close();
        }
        let needed = slots.div_ceil(super::Queue::BITS) as usize;
        if self.words.len() < needed {
            self.words.resize(needed, 0);
        }
        self.index = if needed >= super::Queue::SUMMARY_MIN_WORDS {
            let needed_summary = needed.div_ceil(super::Queue::BITS as usize);
            if self.summary.len() < needed_summary {
                self.summary.resize(needed_summary, 0);
            }
            super::QueueIndex::Summary
        } else {
            super::QueueIndex::Flat
        };
        self.active_len = needed;
        self.min_word = usize::MAX;
        self.max_word = 0;
        self.cursor = 0;
        self.started = false;
        self.last = None;
    }

    #[inline]
    pub(crate) fn is_flat(&self) -> bool {
        self.index == super::QueueIndex::Flat
    }

    // Lends the words of a flat queue nothing was popped from, for a pass that keeps its place in
    // locals. The queue is empty afterwards: the pass must leave every word zero.
    #[inline]
    pub(crate) fn take_flat(&mut self) -> Option<super::Waiting<'_>> {
        if self.index != super::QueueIndex::Flat || self.started {
            return None;
        }
        let (low, high) = if self.min_word <= self.max_word {
            (self.min_word, self.max_word)
        } else {
            (0, 0)
        };
        self.min_word = usize::MAX;
        self.max_word = 0;
        Some(super::Waiting {
            words: self.words.get_mut(..self.active_len)?,
            low,
            high,
        })
    }

    #[inline]
    fn set_slot_flat(&mut self, slot: u32) -> Result<(), session::InvariantError> {
        let misplaced = session::InvariantError {
            at: "queue::insert",
        };
        let w = (slot / super::Queue::BITS) as usize;
        if w >= self.active_len {
            return Err(misplaced);
        }
        let word = self.words.get_mut(w).ok_or(misplaced)?;
        *word |= 1_u64 << (slot % super::Queue::BITS);
        if w < self.min_word {
            self.min_word = w;
        }
        if w > self.max_word {
            self.max_word = w;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn insert_forward_flat(&mut self, slot: u32) -> Result<(), session::InvariantError> {
        if self.last.is_some_and(|last| slot <= last) {
            return Err(session::InvariantError {
                at: "queue::insert",
            });
        }
        self.set_slot_flat(slot)
    }

    #[inline]
    pub(crate) fn insert_backward_flat(
        &mut self,
        slot: u32,
    ) -> Result<(), session::InvariantError> {
        if self.last.is_some_and(|last| slot >= last) {
            return Err(session::InvariantError {
                at: "queue::insert",
            });
        }
        self.set_slot_flat(slot)
    }

    #[inline]
    pub(crate) fn pop_forward_flat(&mut self) -> Option<u32> {
        if self.min_word > self.max_word {
            return None;
        }
        if !self.started {
            self.cursor = self.min_word;
            self.started = true;
        }
        while self.cursor <= self.max_word {
            let word = self.words.get_mut(self.cursor)?;
            let bits = *word;
            if bits == 0 {
                self.cursor += 1;
                continue;
            }
            let bit = bits.trailing_zeros();
            *word = bits & (bits - 1);
            let slot = u32::try_from(self.cursor)
                .ok()?
                .checked_mul(super::Queue::BITS)?
                + bit;
            self.last = Some(slot);
            return Some(slot);
        }
        self.min_word = usize::MAX;
        self.max_word = 0;
        self.started = false;
        None
    }

    #[inline]
    pub(crate) fn pop_backward_flat(&mut self) -> Option<u32> {
        if self.min_word > self.max_word {
            return None;
        }
        if !self.started {
            self.cursor = self.max_word;
            self.started = true;
        }
        loop {
            let word = self.words.get_mut(self.cursor)?;
            let bits = *word;
            if bits == 0 {
                if self.cursor <= self.min_word {
                    self.min_word = usize::MAX;
                    self.max_word = 0;
                    self.started = false;
                    return None;
                }
                self.cursor -= 1;
                continue;
            }
            let bit = super::Queue::BITS - 1 - bits.leading_zeros();
            *word = bits & !(1_u64 << bit);
            let slot = u32::try_from(self.cursor)
                .ok()?
                .checked_mul(super::Queue::BITS)?
                + bit;
            self.last = Some(slot);
            return Some(slot);
        }
    }

    #[inline]
    fn set_slot(&mut self, slot: u32) -> Result<(), session::InvariantError> {
        let misplaced = session::InvariantError {
            at: "queue::insert",
        };
        let w = (slot / super::Queue::BITS) as usize;
        if w >= self.active_len {
            return Err(misplaced);
        }
        let word = self.words.get_mut(w).ok_or(misplaced)?;
        *word |= 1_u64 << (slot % super::Queue::BITS);
        if self.index == super::QueueIndex::Summary {
            let s = w >> 6;
            let s_word = self.summary.get_mut(s).ok_or(misplaced)?;
            *s_word |= 1_u64 << (w & 63);
        }
        if w < self.min_word {
            self.min_word = w;
        }
        if w > self.max_word {
            self.max_word = w;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn insert_forward(&mut self, slot: u32) -> Result<(), session::InvariantError> {
        if self.last.is_some_and(|last| slot <= last) {
            return Err(session::InvariantError {
                at: "queue::insert",
            });
        }
        self.set_slot(slot)
    }

    #[inline]
    pub(crate) fn insert_backward(&mut self, slot: u32) -> Result<(), session::InvariantError> {
        if self.last.is_some_and(|last| slot >= last) {
            return Err(session::InvariantError {
                at: "queue::insert",
            });
        }
        self.set_slot(slot)
    }

    #[inline]
    pub(crate) fn pop_forward(&mut self) -> Option<u32> {
        if self.min_word > self.max_word {
            return None;
        }
        if !self.started {
            self.cursor = self.min_word;
            self.started = true;
        }
        if self.index == super::QueueIndex::Flat {
            while self.cursor <= self.max_word {
                let word = self.words.get_mut(self.cursor)?;
                let bits = *word;
                if bits == 0 {
                    self.cursor += 1;
                    continue;
                }
                let bit = bits.trailing_zeros();
                *word = bits & (bits - 1);
                let slot = u32::try_from(self.cursor)
                    .ok()?
                    .checked_mul(super::Queue::BITS)?
                    + bit;
                self.last = Some(slot);
                return Some(slot);
            }
            self.min_word = usize::MAX;
            self.max_word = 0;
            self.started = false;
            return None;
        }
        if let Some(word) = self.words.get_mut(self.cursor)
            && *word != 0
        {
            let bits = *word;
            let bit = bits.trailing_zeros();
            let rem = bits & (bits - 1);
            *word = rem;
            if rem == 0
                && let Some(s_word) = self.summary.get_mut(self.cursor >> 6)
            {
                *s_word &= !(1_u64 << (self.cursor & 63));
            }
            let slot = u32::try_from(self.cursor)
                .ok()?
                .checked_mul(super::Queue::BITS)?
                + bit;
            self.last = Some(slot);
            return Some(slot);
        }
        let max_s = self.max_word >> 6;
        let mut s = self.cursor >> 6;
        while s <= max_s {
            let sm = *self.summary.get(s)?;
            if sm == 0 {
                s += 1;
                continue;
            }
            let sw_bit = sm.trailing_zeros() as usize;
            let w_idx = (s << 6) + sw_bit;
            self.cursor = w_idx;
            let word = self.words.get_mut(w_idx)?;
            let bits = *word;
            if bits == 0 {
                if let Some(s_word) = self.summary.get_mut(s) {
                    *s_word &= !(1_u64 << sw_bit);
                }
                continue;
            }
            let bit = bits.trailing_zeros();
            let rem = bits & (bits - 1);
            *word = rem;
            if rem == 0
                && let Some(s_word) = self.summary.get_mut(s)
            {
                *s_word &= !(1_u64 << sw_bit);
            }
            let slot = u32::try_from(w_idx).ok()?.checked_mul(super::Queue::BITS)? + bit;
            self.last = Some(slot);
            return Some(slot);
        }
        self.min_word = usize::MAX;
        self.max_word = 0;
        self.started = false;
        None
    }

    #[inline]
    pub(crate) fn pop_backward(&mut self) -> Option<u32> {
        if self.min_word > self.max_word {
            return None;
        }
        if !self.started {
            self.cursor = self.max_word;
            self.started = true;
        }
        if self.index == super::QueueIndex::Flat {
            loop {
                let word = self.words.get_mut(self.cursor)?;
                let bits = *word;
                if bits == 0 {
                    if self.cursor <= self.min_word {
                        self.min_word = usize::MAX;
                        self.max_word = 0;
                        self.started = false;
                        return None;
                    }
                    self.cursor -= 1;
                    continue;
                }
                let bit = super::Queue::BITS - 1 - bits.leading_zeros();
                *word = bits & !(1_u64 << bit);
                let slot = u32::try_from(self.cursor)
                    .ok()?
                    .checked_mul(super::Queue::BITS)?
                    + bit;
                self.last = Some(slot);
                return Some(slot);
            }
        }
        if let Some(word) = self.words.get_mut(self.cursor)
            && *word != 0
        {
            let bits = *word;
            let bit = super::Queue::BITS - 1 - bits.leading_zeros();
            let rem = bits & !(1_u64 << bit);
            *word = rem;
            if rem == 0
                && let Some(s_word) = self.summary.get_mut(self.cursor >> 6)
            {
                *s_word &= !(1_u64 << (self.cursor & 63));
            }
            let slot = u32::try_from(self.cursor)
                .ok()?
                .checked_mul(super::Queue::BITS)?
                + bit;
            self.last = Some(slot);
            return Some(slot);
        }
        let min_s = self.min_word >> 6;
        let mut s = self.cursor >> 6;
        loop {
            let sm = *self.summary.get(s)?;
            if sm == 0 {
                if s <= min_s {
                    break;
                }
                s -= 1;
                continue;
            }
            let sw_bit = 63 - sm.leading_zeros() as usize;
            let w_idx = (s << 6) + sw_bit;
            self.cursor = w_idx;
            let word = self.words.get_mut(w_idx)?;
            let bits = *word;
            if bits == 0 {
                if let Some(s_word) = self.summary.get_mut(s) {
                    *s_word &= !(1_u64 << sw_bit);
                }
                continue;
            }
            let bit = super::Queue::BITS - 1 - bits.leading_zeros();
            let rem = bits & !(1_u64 << bit);
            *word = rem;
            if rem == 0
                && let Some(s_word) = self.summary.get_mut(s)
            {
                *s_word &= !(1_u64 << sw_bit);
            }
            let slot = u32::try_from(w_idx).ok()?.checked_mul(super::Queue::BITS)? + bit;
            self.last = Some(slot);
            return Some(slot);
        }
        self.min_word = usize::MAX;
        self.max_word = 0;
        self.started = false;
        None
    }

    // Empties the queue, as it was new, and returns the words its pass read.
    pub(crate) fn close(&mut self) -> u64 {
        let words = self.active_len as u64;
        if self.min_word <= self.max_word {
            match self.index {
                super::QueueIndex::Flat => {
                    let end = self.max_word.saturating_add(1).min(self.words.len());
                    if let Some(slice) = self.words.get_mut(self.min_word..end) {
                        slice.fill(0);
                    }
                }
                super::QueueIndex::Summary => {
                    let min_s = self.min_word >> 6;
                    let max_s = (self.max_word >> 6).min(self.summary.len().saturating_sub(1));
                    if let Some(summary_slice) = self.summary.get_mut(min_s..=max_s) {
                        for (offset, s_slot) in summary_slice.iter_mut().enumerate() {
                            let mut sm = *s_slot;
                            if sm == 0 {
                                continue;
                            }
                            *s_slot = 0;
                            let s_base = (min_s + offset) << 6;
                            while sm != 0 {
                                let sw_bit = sm.trailing_zeros() as usize;
                                sm &= sm - 1;
                                if let Some(w_slot) = self.words.get_mut(s_base + sw_bit) {
                                    *w_slot = 0;
                                }
                            }
                        }
                    }
                }
            }
        }
        self.index = super::QueueIndex::Flat;
        self.active_len = 0;
        self.min_word = usize::MAX;
        self.max_word = 0;
        self.cursor = 0;
        self.started = false;
        self.last = None;
        words
    }
}
