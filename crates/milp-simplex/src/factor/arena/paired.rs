//! Paired key/value line storage whose entries carry the slot of their twin in the crossing table.

use milp_core::index;

use crate::factor::route;
use crate::session;

// Growable per-line paired key/value storage with spare slots and automatic compaction.
#[derive(Debug, PartialEq)]
pub(crate) struct Paired<I, K, V> {
    spans: index::Vec<I, super::Span>,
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
    spans: &'a [super::Span],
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
    pub(crate) fn successors(&self, slot: usize) -> Option<route::Line<'a, K>> {
        let span = self.spans.get(slot)?;
        Some(route::Line {
            pool: self.keys,
            begin: span.start as usize,
            length: span.length as usize,
        })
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
        self.spans.fill(lines, super::Span::default());
        self.capacities.fill(lines, 0);
        self.keys.clear();
        self.values.clear();
        self.twins.clear();
        self.reserved = 0;
    }

    // Lays the emptied lines out back to back with the given capacities, so loading a known shape
    // neither relocates a line nor leaves holes between lines.
    pub(crate) fn lay_out(
        &mut self,
        capacities: &index::Vec<I, u32>,
        filler: (K, V),
    ) -> Result<(), session::InvariantError> {
        self.reserved = super::lay_out_spans(&mut self.spans, &mut self.capacities, capacities)?;
        self.keys.clear();
        self.keys.resize(self.reserved, filler.0);
        self.values.clear();
        self.values.resize(self.reserved, filler.1);
        self.twins.clear();
        self.twins.resize(self.reserved, 0);
        Ok(())
    }

    #[inline]
    pub(crate) fn line(&self, line: I) -> Option<(&[K], &[V])> {
        let (begin, end) = super::line_bounds(&self.spans, line)?;

        Some((self.keys.get(begin..end)?, self.values.get(begin..end)?))
    }

    #[inline]
    pub(crate) fn keys(&self, line: I) -> Option<&[K]> {
        let (begin, end) = super::line_bounds(&self.spans, line)?;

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

    #[inline]
    pub(crate) fn push_twin(
        &mut self,
        line: I,
        key: K,
        value: V,
        twin: u32,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: "arena::push" };
        let cap = *self.capacities.get(line).ok_or(missing)?;
        let span = self.spans.get_mut(line).ok_or(missing)?;
        if span.length < cap {
            let idx = span.start as usize + span.length as usize;
            *self.keys.get_mut(idx).ok_or(missing)? = key;
            *self.values.get_mut(idx).ok_or(missing)? = value;
            *self.twins.get_mut(idx).ok_or(missing)? = twin;
            span.length += 1;
            return Ok(());
        }
        self.relocate(line, (key, value))?;
        let span = self.spans.get_mut(line).ok_or(missing)?;
        let idx = span.start as usize + span.length as usize;
        *self.keys.get_mut(idx).ok_or(missing)? = key;
        *self.values.get_mut(idx).ok_or(missing)? = value;
        *self.twins.get_mut(idx).ok_or(missing)? = twin;
        span.length += 1;
        Ok(())
    }

    // Appends an entry whose twin is not known yet to a line laid out with room for it; `filled`
    // checks the room afterwards, all lines at once.
    #[inline]
    pub(crate) fn fill(
        &mut self,
        line: I,
        key: K,
        value: V,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: "arena::fill" };
        let span = self.spans.get_mut(line).ok_or(missing)?;
        let idx = span.start as usize + span.length as usize;
        *self.keys.get_mut(idx).ok_or(missing)? = key;
        *self.values.get_mut(idx).ok_or(missing)? = value;
        span.length += 1;
        Ok(())
    }

    // Whether every line kept within its room.
    pub(crate) fn filled(&self) -> bool {
        self.spans
            .values()
            .iter()
            .zip(self.capacities.values())
            .all(|(span, &capacity)| span.length <= capacity)
    }

    // Drops the entry in `dropped` and gives each of the others, moved up in order, the twin that
    // `link` returns for its new slot. Returns how many are left.
    #[inline]
    pub(crate) fn relink_without(
        &mut self,
        line: I,
        dropped: u32,
        mut link: impl FnMut(u32, K, V) -> Result<u32, session::InvariantError>,
    ) -> Result<u32, session::InvariantError> {
        let missing = session::InvariantError {
            at: "arena::relink_without",
        };
        let span = self.spans.get_mut(line).ok_or(missing)?;
        if dropped >= span.length {
            return Err(missing);
        }
        let (begin, end) = (
            span.start as usize,
            span.start as usize + span.length as usize,
        );
        span.length -= 1;
        let keys = self.keys.get_mut(begin..end).ok_or(missing)?;
        let values = self.values.get_mut(begin..end).ok_or(missing)?;
        let twins = self.twins.get_mut(begin..end).ok_or(missing)?;

        let mut kept = 0_u32;
        for slot in 0..=span.length {
            if slot == dropped {
                continue;
            }
            let key = *keys.get(slot as usize).ok_or(missing)?;
            let value = *values.get(slot as usize).ok_or(missing)?;
            let to = kept as usize;
            if kept != slot {
                *keys.get_mut(to).ok_or(missing)? = key;
                *values.get_mut(to).ok_or(missing)? = value;
            }
            *twins.get_mut(to).ok_or(missing)? = link(kept, key, value)?;
            kept += 1;
        }
        Ok(kept)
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

    #[cold]
    #[inline(never)]
    fn relocate(&mut self, line: I, filler: (K, V)) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "arena::relocate",
        };
        let old = *self.capacities.get(line).ok_or(missing)?;
        let capacity = super::next_capacity(old);

        if self.keys.len() + capacity as usize > 2 * self.reserved + 1024 {
            self.compact(filler)?;
        }

        let (begin, end) = super::line_bounds(&self.spans, line).ok_or(missing)?;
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
        // Most lines hold a few entries, so the arrays are sized once and each line's three parts
        // copied in one loop. Slots past a line's length are never read.
        let live = self
            .spans
            .values()
            .iter()
            .filter(|span| span.length > 0)
            .try_fold(0_usize, |sum, span| {
                sum.checked_add(span.length.saturating_add(spare) as usize)
            })
            .ok_or(missing)?;
        self.scratch_keys.resize(live, filler.0);
        self.scratch_values.resize(live, filler.1);
        self.scratch_twins.resize(live, 0);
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
            let from = span.start as usize..span.start as usize + length as usize;
            let start = new_reserved;
            let to = start..start + length as usize;
            let read = self
                .keys
                .get(from.clone())
                .ok_or(missing)?
                .iter()
                .zip(self.values.get(from.clone()).ok_or(missing)?)
                .zip(self.twins.get(from).ok_or(missing)?);
            let write = self
                .scratch_keys
                .get_mut(to.clone())
                .ok_or(missing)?
                .iter_mut()
                .zip(self.scratch_values.get_mut(to.clone()).ok_or(missing)?)
                .zip(self.scratch_twins.get_mut(to).ok_or(missing)?);
            for (((key, value), twin), ((&from_key, &from_value), &from_twin)) in write.zip(read) {
                *key = from_key;
                *value = from_value;
                *twin = from_twin;
            }
            span.start = u32::try_from(start).map_err(|_| missing)?;
            let cap = length.saturating_add(spare);
            *cap_slot = cap;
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

#[cfg(test)]
mod tests {
    use milp_core::index::{self, Key as _};

    use crate::slot;

    #[test]
    fn packing_in_order_keeps_every_lines_entries_and_twins() {
        let pushed = [5_u32, 0, 1, 3];
        let mut capacities = index::Vec::new();
        for room in [1_u32, 0, 1, 3] {
            capacities.push(room);
        }
        let mut paired = super::Paired::new();
        paired.reset(4);
        paired.lay_out(&capacities, (0_u32, 0.0)).unwrap();
        for (line, &count) in (0_u32..).zip(&pushed) {
            for turn in 0..count {
                let key = 10 * line + turn;
                paired
                    .push_twin(slot::Row::from_slot(line), key, f64::from(key), key + 100)
                    .unwrap();
            }
        }
        // Packed twice, so the second run writes over buffers the first left behind.
        for order in [[2_u32, 0, 3, 1], [3, 1, 0, 2]] {
            paired
                .compact_ordered(order.into_iter().map(slot::Row::from_slot), (0, 0.0), 2)
                .unwrap();
            for (line, &count) in (0_u32..).zip(&pushed) {
                let row = slot::Row::from_slot(line);
                let keys: Vec<u32> = (0..count).map(|turn| 10 * line + turn).collect();
                let values: Vec<f64> = keys.iter().map(|&key| f64::from(key)).collect();
                assert_eq!(paired.line(row), Some((keys.as_slice(), values.as_slice())));
                for (slot, &key) in keys.iter().enumerate() {
                    assert_eq!(paired.key_twin_at(row, slot), Some((key, key + 100)));
                }
            }
        }
        for line in 0_u32..4 {
            for turn in 0..3 {
                let row = slot::Row::from_slot(line);
                paired.push_twin(row, 1_000 + turn, 0.0, 0).unwrap();
            }
            let row = slot::Row::from_slot(line);
            assert_eq!(
                paired.keys(row).map(|keys| keys.len()),
                pushed.get(line as usize).map(|&count| count as usize + 3)
            );
        }
    }
}
