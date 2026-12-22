//! Growable per-line entry arena with spare slots and automatic compaction, because factorisation and updates reuse line storage across pivots.

use milp_core::index;

use crate::session;

const MINIMUM_CAPACITY: u32 = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Span {
    start: u32,
    length: u32,
}

fn line_bounds<I: index::Key>(spans: &index::Vec<I, Span>, line: I) -> Option<(usize, usize)> {
    let span = spans.get(line)?;
    let begin = span.start as usize;

    Some((begin, begin + span.length as usize))
}

fn next_capacity(old: u32) -> u32 {
    old.saturating_mul(2).max(MINIMUM_CAPACITY)
}

// Growable per-line entry storage with spare slots and automatic compaction.
#[derive(Debug, PartialEq)]
pub(crate) struct Arena<I, E> {
    spans: index::Vec<I, Span>,
    capacities: index::Vec<I, u32>,
    entries: Vec<E>,
    scratch: Vec<E>,
    reserved: usize,
}

impl<I: index::Key, E: Copy> Arena<I, E> {
    pub(crate) fn new() -> Arena<I, E> {
        Arena {
            spans: index::Vec::new(),
            capacities: index::Vec::new(),
            entries: Vec::new(),
            scratch: Vec::new(),
            reserved: 0,
        }
    }

    pub(crate) fn reset(&mut self, lines: u32) {
        self.spans.fill(lines, Span::default());
        self.capacities.fill(lines, 0);
        self.entries.clear();
        self.reserved = 0;
    }

    pub(crate) fn line(&self, line: I) -> Option<&[E]> {
        let (begin, end) = self.bounds(line)?;

        self.entries.get(begin..end)
    }

    pub(crate) fn line_mut(&mut self, line: I) -> Option<&mut [E]> {
        let (begin, end) = self.bounds(line)?;

        self.entries.get_mut(begin..end)
    }

    pub(crate) fn length(&self, line: I) -> Option<u32> {
        self.spans.get(line).map(|span| span.length)
    }

    pub(crate) fn clear(&mut self, line: I) -> Result<(), session::InvariantError> {
        let span = self
            .spans
            .get_mut(line)
            .ok_or(session::InvariantError { at: "arena::clear" })?;

        span.length = 0;
        Ok(())
    }

    pub(crate) fn push(&mut self, line: I, entry: E) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: "arena::push" };
        let span = *self.spans.get(line).ok_or(missing)?;
        let cap = *self.capacities.get(line).ok_or(missing)?;

        if span.length == cap {
            self.relocate(line, entry)?;
        }

        let span = self.spans.get_mut(line).ok_or(missing)?;
        let start = span.start as usize;
        let length = span.length as usize;
        *self.entries.get_mut(start + length).ok_or(missing)? = entry;
        span.length += 1;
        Ok(())
    }

    // Swaps the entry in `slot` with the line's last entry and drops it.
    pub(crate) fn remove_at(&mut self, line: I, slot: u32) -> Result<E, session::InvariantError> {
        let missing = session::InvariantError {
            at: "arena::remove",
        };
        let span = self.spans.get_mut(line).ok_or(missing)?;
        let begin = span.start as usize;
        let length = span.length as usize;
        let last = length.checked_sub(1).ok_or(missing)?;
        if slot as usize > last {
            return Err(missing);
        }
        let entries = self.entries.get_mut(begin..begin + length).ok_or(missing)?;
        entries.swap(slot as usize, last);
        let removed = *entries.get(last).ok_or(missing)?;
        span.length -= 1;
        Ok(removed)
    }

    fn bounds(&self, line: I) -> Option<(usize, usize)> {
        line_bounds(&self.spans, line)
    }

    fn relocate(&mut self, line: I, filler: E) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "arena::relocate",
        };
        let old = *self.capacities.get(line).ok_or(missing)?;
        let capacity = next_capacity(old);

        if self.entries.len() + capacity as usize > 2 * self.reserved + 1024 {
            self.compact(filler)?;
        }

        let (begin, end) = self.bounds(line).ok_or(missing)?;
        let start = self.entries.len();
        self.entries.extend_from_within(begin..end);
        self.entries.resize(start + capacity as usize, filler);

        let span = self.spans.get_mut(line).ok_or(missing)?;
        span.start = u32::try_from(start).map_err(|_| missing)?;
        *self.capacities.get_mut(line).ok_or(missing)? = capacity;
        self.reserved = self
            .reserved
            .checked_add(capacity as usize)
            .and_then(|reserved| reserved.checked_sub(old as usize))
            .ok_or(missing)?;
        Ok(())
    }

    fn compact(&mut self, filler: E) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "arena::compact",
        };

        self.scratch.clear();
        self.scratch.reserve(self.reserved);
        for (span, &cap) in self
            .spans
            .values_mut()
            .iter_mut()
            .zip(self.capacities.values())
        {
            let begin = span.start as usize;
            let live = self
                .entries
                .get(begin..begin + span.length as usize)
                .ok_or(missing)?;

            span.start = u32::try_from(self.scratch.len()).map_err(|_| missing)?;
            self.scratch.extend_from_slice(live);
            let spare = cap.checked_sub(span.length).ok_or(missing)?;
            self.scratch
                .resize(self.scratch.len() + spare as usize, filler);
        }

        std::mem::swap(&mut self.entries, &mut self.scratch);
        self.scratch.clear();
        self.reserved = self.entries.len();
        Ok(())
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl<I, E: Clone> Clone for Arena<I, E> {
    fn clone(&self) -> Arena<I, E> {
        Arena {
            spans: self.spans.clone(),
            capacities: self.capacities.clone(),
            entries: self.entries.clone(),
            scratch: self.scratch.clone(),
            reserved: self.reserved,
        }
    }

    fn clone_from(&mut self, source: &Arena<I, E>) {
        self.spans.clone_from(&source.spans);
        self.capacities.clone_from(&source.capacities);
        self.entries.clone_from(&source.entries);
        self.scratch.clone_from(&source.scratch);
        self.reserved = source.reserved;
    }
}

// Growable per-line paired key/value storage with spare slots and automatic compaction.
#[derive(Debug, PartialEq)]
pub(crate) struct Paired<I, K, V> {
    spans: index::Vec<I, Span>,
    capacities: index::Vec<I, u32>,
    keys: Vec<K>,
    values: Vec<V>,
    twins: Vec<u32>,
    scratch_keys: Vec<K>,
    scratch_values: Vec<V>,
    scratch_twins: Vec<u32>,
    reserved: usize,
}

// Borrowed slice view over a `Paired` arena for tight loops to hoist slice pointers out of
// inner loops without re-chasing fields on `&Entries` or `&Upper`.
#[derive(Clone, Copy)]
pub(crate) struct LineView<'a, K, V> {
    spans: &'a [Span],
    keys: &'a [K],
    values: &'a [V],
}

impl<'a, K, V> LineView<'a, K, V> {
    #[inline]
    pub(crate) fn line(&self, slot: usize) -> Option<(&'a [K], &'a [V])> {
        let span = self.spans.get(slot)?;
        let begin = span.start as usize;
        let end = begin + span.length as usize;
        Some((self.keys.get(begin..end)?, self.values.get(begin..end)?))
    }

    #[inline]
    pub(crate) fn keys(&self, slot: usize) -> Option<&'a [K]> {
        let span = self.spans.get(slot)?;
        let begin = span.start as usize;
        let end = begin + span.length as usize;
        self.keys.get(begin..end)
    }
}

impl<I: index::Key, K: Copy, V: Copy> Paired<I, K, V> {
    pub(crate) fn new() -> Paired<I, K, V> {
        Paired {
            spans: index::Vec::new(),
            capacities: index::Vec::new(),
            keys: Vec::new(),
            values: Vec::new(),
            twins: Vec::new(),
            scratch_keys: Vec::new(),
            scratch_values: Vec::new(),
            scratch_twins: Vec::new(),
            reserved: 0,
        }
    }

    #[inline]
    pub(crate) fn view(&self) -> LineView<'_, K, V> {
        LineView {
            spans: self.spans.values(),
            keys: &self.keys,
            values: &self.values,
        }
    }

    pub(crate) fn reset(&mut self, lines: u32) {
        self.spans.fill(lines, Span::default());
        self.capacities.fill(lines, 0);
        self.keys.clear();
        self.values.clear();
        self.twins.clear();
        self.reserved = 0;
    }

    #[inline]
    pub(crate) fn line(&self, line: I) -> Option<(&[K], &[V])> {
        let (begin, end) = line_bounds(&self.spans, line)?;

        Some((self.keys.get(begin..end)?, self.values.get(begin..end)?))
    }

    #[inline]
    pub(crate) fn keys(&self, line: I) -> Option<&[K]> {
        let (begin, end) = line_bounds(&self.spans, line)?;

        self.keys.get(begin..end)
    }

    pub(crate) fn length(&self, line: I) -> Option<u32> {
        self.spans.get(line).map(|span| span.length)
    }

    pub(crate) fn clear(&mut self, line: I) -> Result<(), session::InvariantError> {
        let span = self
            .spans
            .get_mut(line)
            .ok_or(session::InvariantError { at: "arena::clear" })?;

        span.length = 0;
        Ok(())
    }

    #[inline]
    pub(crate) fn key_twin_at(&self, line: I, slot: usize) -> Option<(K, u32)> {
        let span = self.spans.get(line)?;
        if slot >= span.length as usize {
            return None;
        }
        let idx = span.start as usize + slot;
        Some((*self.keys.get(idx)?, *self.twins.get(idx)?))
    }

    #[inline]
    pub(crate) fn set_twin_at(
        &mut self,
        line: I,
        slot: u32,
        twin: u32,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "arena::set_twin_at",
        };
        let span = self.spans.get(line).ok_or(missing)?;
        if slot >= span.length {
            return Err(missing);
        }
        let idx = span.start as usize + usize::try_from(slot).map_err(|_| missing)?;
        *self.twins.get_mut(idx).ok_or(missing)? = twin;
        Ok(())
    }

    pub(crate) fn push_twin(
        &mut self,
        line: I,
        key: K,
        value: V,
        twin: u32,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: "arena::push" };
        let span = *self.spans.get(line).ok_or(missing)?;
        let cap = *self.capacities.get(line).ok_or(missing)?;

        if span.length == cap {
            self.relocate(line, (key, value))?;
        }

        let span = self.spans.get_mut(line).ok_or(missing)?;
        let start = span.start as usize;
        let length = span.length as usize;
        *self.keys.get_mut(start + length).ok_or(missing)? = key;
        *self.values.get_mut(start + length).ok_or(missing)? = value;
        *self.twins.get_mut(start + length).ok_or(missing)? = twin;
        span.length += 1;
        Ok(())
    }

    pub(crate) fn swap_remove_at(
        &mut self,
        line: I,
        slot: u32,
    ) -> Result<Option<(K, u32)>, session::InvariantError> {
        let missing = session::InvariantError {
            at: "arena::remove",
        };
        let span = self.spans.get_mut(line).ok_or(missing)?;
        let begin = span.start as usize;
        let length = span.length as usize;
        let idx = usize::try_from(slot).map_err(|_| missing)?;
        if idx >= length {
            return Err(missing);
        }
        let last = length - 1;
        span.length -= 1;
        if idx == last {
            return Ok(None);
        }
        self.keys
            .get_mut(begin..begin + length)
            .ok_or(missing)?
            .swap(idx, last);
        self.values
            .get_mut(begin..begin + length)
            .ok_or(missing)?
            .swap(idx, last);
        self.twins
            .get_mut(begin..begin + length)
            .ok_or(missing)?
            .swap(idx, last);
        let moved_key = *self.keys.get(begin + idx).ok_or(missing)?;
        let moved_twin = *self.twins.get(begin + idx).ok_or(missing)?;
        Ok(Some((moved_key, moved_twin)))
    }

    fn relocate(&mut self, line: I, filler: (K, V)) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "arena::relocate",
        };
        let old = *self.capacities.get(line).ok_or(missing)?;
        let capacity = next_capacity(old);

        if self.keys.len() + capacity as usize > 2 * self.reserved + 1024 {
            self.compact(filler)?;
        }

        let (begin, end) = line_bounds(&self.spans, line).ok_or(missing)?;
        let start = self.keys.len();
        self.keys.extend_from_within(begin..end);
        self.keys.resize(start + capacity as usize, filler.0);
        self.values.extend_from_within(begin..end);
        self.values.resize(start + capacity as usize, filler.1);
        self.twins.extend_from_within(begin..end);
        self.twins.resize(start + capacity as usize, 0);

        let span = self.spans.get_mut(line).ok_or(missing)?;
        span.start = u32::try_from(start).map_err(|_| missing)?;
        *self.capacities.get_mut(line).ok_or(missing)? = capacity;
        self.reserved = self
            .reserved
            .checked_add(capacity as usize)
            .and_then(|reserved| reserved.checked_sub(old as usize))
            .ok_or(missing)?;
        Ok(())
    }

    fn compact(&mut self, filler: (K, V)) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "arena::compact",
        };

        self.scratch_keys.clear();
        self.scratch_keys.reserve(self.reserved);
        self.scratch_values.clear();
        self.scratch_values.reserve(self.reserved);
        self.scratch_twins.clear();
        self.scratch_twins.reserve(self.reserved);
        for (span, &cap) in self
            .spans
            .values_mut()
            .iter_mut()
            .zip(self.capacities.values())
        {
            let begin = span.start as usize;
            let end = begin + span.length as usize;
            let live_keys = self.keys.get(begin..end).ok_or(missing)?;
            let live_values = self.values.get(begin..end).ok_or(missing)?;
            let live_twins = self.twins.get(begin..end).ok_or(missing)?;

            span.start = u32::try_from(self.scratch_keys.len()).map_err(|_| missing)?;
            self.scratch_keys.extend_from_slice(live_keys);
            self.scratch_values.extend_from_slice(live_values);
            self.scratch_twins.extend_from_slice(live_twins);
            let spare = cap.checked_sub(span.length).ok_or(missing)?;
            let new_len = self.scratch_keys.len() + spare as usize;
            self.scratch_keys.resize(new_len, filler.0);
            self.scratch_values.resize(new_len, filler.1);
            self.scratch_twins.resize(new_len, 0);
        }

        std::mem::swap(&mut self.keys, &mut self.scratch_keys);
        std::mem::swap(&mut self.values, &mut self.scratch_values);
        std::mem::swap(&mut self.twins, &mut self.scratch_twins);
        self.scratch_keys.clear();
        self.scratch_values.clear();
        self.scratch_twins.clear();
        self.reserved = self.keys.len();
        Ok(())
    }

    // Packs lines contiguously in `order` so sequential sweeps stream keys and values from cache,
    // leaving small spare capacity on non-empty lines so updates avoid immediate relocations.
    pub(crate) fn compact_ordered(
        &mut self,
        order: impl Iterator<Item = I>,
        filler: (K, V),
        spare: u32,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "arena::compact_ordered",
        };
        self.scratch_keys.clear();
        self.scratch_values.clear();
        self.scratch_twins.clear();
        let mut new_reserved = 0_usize;
        for line in order {
            let span = self.spans.get_mut(line).ok_or(missing)?;
            let cap_slot = self.capacities.get_mut(line).ok_or(missing)?;
            let length = span.length;
            if length == 0 {
                span.start = 0;
                *cap_slot = 0;
                continue;
            }
            let begin = span.start as usize;
            let end = begin + length as usize;
            let live_keys = self.keys.get(begin..end).ok_or(missing)?;
            let live_values = self.values.get(begin..end).ok_or(missing)?;
            let live_twins = self.twins.get(begin..end).ok_or(missing)?;
            let start = self.scratch_keys.len();
            span.start = u32::try_from(start).map_err(|_| missing)?;
            let cap = length.saturating_add(spare);
            *cap_slot = cap;
            self.scratch_keys.extend_from_slice(live_keys);
            self.scratch_values.extend_from_slice(live_values);
            self.scratch_twins.extend_from_slice(live_twins);
            let new_len = start + cap as usize;
            self.scratch_keys.resize(new_len, filler.0);
            self.scratch_values.resize(new_len, filler.1);
            self.scratch_twins.resize(new_len, 0);
            new_reserved += cap as usize;
        }
        std::mem::swap(&mut self.keys, &mut self.scratch_keys);
        std::mem::swap(&mut self.values, &mut self.scratch_values);
        std::mem::swap(&mut self.twins, &mut self.scratch_twins);
        self.scratch_keys.clear();
        self.scratch_values.clear();
        self.scratch_twins.clear();
        self.reserved = new_reserved;
        Ok(())
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl<I, K: Clone, V: Clone> Clone for Paired<I, K, V> {
    fn clone(&self) -> Paired<I, K, V> {
        Paired {
            spans: self.spans.clone(),
            capacities: self.capacities.clone(),
            keys: self.keys.clone(),
            values: self.values.clone(),
            twins: self.twins.clone(),
            scratch_keys: self.scratch_keys.clone(),
            scratch_values: self.scratch_values.clone(),
            scratch_twins: self.scratch_twins.clone(),
            reserved: self.reserved,
        }
    }

    fn clone_from(&mut self, source: &Paired<I, K, V>) {
        self.spans.clone_from(&source.spans);
        self.capacities.clone_from(&source.capacities);
        self.keys.clone_from(&source.keys);
        self.values.clone_from(&source.values);
        self.twins.clone_from(&source.twins);
        self.scratch_keys.clone_from(&source.scratch_keys);
        self.scratch_values.clone_from(&source.scratch_values);
        self.scratch_twins.clone_from(&source.scratch_twins);
        self.reserved = source.reserved;
    }
}
