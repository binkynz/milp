//! Line storage in pairs of crossing tables, whose entries know the slot of their twin in the other.
//!
//! What a solve reads of an entry lies side by side, because most lines hold a few entries and a
//! solve visits them in no memory order: a short line then costs one cache line to reach. The
//! twins, which only updates read, are kept apart.

use std::ops::Range;

use milp_core::index;

use crate::session;

// Growable per-line entry storage with spare slots and automatic compaction.
#[derive(Debug, PartialEq)]
pub(crate) struct Paired<I, E> {
    spans: index::Vec<I, super::Span>,
    capacities: index::Vec<I, u32>,
    entries: Vec<E>,
    twins: Vec<u32>,
    scratch: Vec<E>,
    scratch_twins: Vec<u32>,
    reserved: usize,
    compactions: u32,
}

// Borrowed slice view over a `Paired` arena for tight loops to hoist slice pointers out of
// inner loops without re-chasing fields on `&Entries` or `&Upper`.
#[derive(Clone, Copy)]
pub(crate) struct LineView<'a, E> {
    spans: &'a [super::Span],
    entries: &'a [E],
}

impl<'a, E> LineView<'a, E> {
    // The line a span held elsewhere marks out.
    #[inline]
    pub(crate) fn at(&self, span: super::Span) -> Option<&'a [E]> {
        let begin = span.start as usize;
        self.entries.get(begin..begin + span.length as usize)
    }

    #[inline]
    pub(crate) fn line(&self, slot: usize) -> Option<&'a [E]> {
        self.at(*self.spans.get(slot)?)
    }
}

impl<I: index::Key, E: Copy> Paired<I, E> {
    pub(crate) fn new() -> Paired<I, E> {
        Paired {
            spans: index::Vec::new(),
            capacities: index::Vec::new(),
            entries: Vec::new(),
            twins: Vec::new(),
            scratch: Vec::new(),
            scratch_twins: Vec::new(),
            reserved: 0,
            compactions: 0,
        }
    }

    pub(crate) fn span(&self, line: I) -> Option<super::Span> {
        self.spans.get(line).copied()
    }

    // How many times pushing has moved every line at once.
    pub(crate) fn compactions(&self) -> u32 {
        self.compactions
    }

    #[inline]
    pub(crate) fn view(&self) -> LineView<'_, E> {
        LineView {
            spans: self.spans.values(),
            entries: &self.entries,
        }
    }

    pub(crate) fn reset(&mut self, lines: u32) {
        self.spans.fill(lines, super::Span::default());
        self.capacities.fill(lines, 0);
        self.entries.clear();
        self.twins.clear();
        self.reserved = 0;
    }

    // Lays the emptied lines out back to back with the given capacities, so loading a known shape
    // neither relocates a line nor leaves holes between lines.
    pub(crate) fn lay_out(
        &mut self,
        capacities: &index::Vec<I, u32>,
        filler: E,
    ) -> Result<(), session::InvariantError> {
        self.reserved = super::lay_out_spans(&mut self.spans, &mut self.capacities, capacities)?;
        self.entries.clear();
        self.entries.resize(self.reserved, filler);
        self.twins.clear();
        self.twins.resize(self.reserved, 0);
        Ok(())
    }

    #[inline]
    pub(crate) fn line(&self, line: I) -> Option<&[E]> {
        let (begin, end) = super::line_bounds(&self.spans, line)?;

        self.entries.get(begin..end)
    }

    pub(crate) fn length(&self, line: I) -> Option<u32> {
        self.spans.get(line).map(|span| span.length)
    }

    pub(crate) fn clear(&mut self, line: I) -> Result<(), session::InvariantError> {
        let span = self.spans.get_mut(line).ok_or(session::InvariantError {
            at: &"arena::clear",
        })?;

        span.length = 0;
        Ok(())
    }

    #[inline]
    pub(crate) fn twinned_at(&self, line: I, slot: usize) -> Option<(E, u32)> {
        let span = self.spans.get(line)?;
        if slot >= span.length as usize {
            return None;
        }
        let idx = span.start as usize + slot;
        Some((*self.entries.get(idx)?, *self.twins.get(idx)?))
    }

    #[inline]
    pub(crate) fn set_twin_at(
        &mut self,
        line: I,
        slot: u32,
        twin: u32,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"arena::set_twin_at",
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
        entry: E,
        twin: u32,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: &"arena::push" };
        let cap = *self.capacities.get(line).ok_or(missing)?;
        let span = self.spans.get_mut(line).ok_or(missing)?;
        if span.length < cap {
            let idx = span.start as usize + span.length as usize;
            *self.entries.get_mut(idx).ok_or(missing)? = entry;
            *self.twins.get_mut(idx).ok_or(missing)? = twin;
            span.length += 1;
            return Ok(());
        }
        self.relocate(line, entry)?;
        let span = self.spans.get_mut(line).ok_or(missing)?;
        let idx = span.start as usize + span.length as usize;
        *self.entries.get_mut(idx).ok_or(missing)? = entry;
        *self.twins.get_mut(idx).ok_or(missing)? = twin;
        span.length += 1;
        Ok(())
    }

    // Appends an entry whose twin is not known yet to a line laid out with room for it; `filled`
    // checks the room afterwards, all lines at once.
    #[inline]
    pub(crate) fn fill(&mut self, line: I, entry: E) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: &"arena::fill" };
        let span = self.spans.get_mut(line).ok_or(missing)?;
        let idx = span.start as usize + span.length as usize;
        *self.entries.get_mut(idx).ok_or(missing)? = entry;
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
        mut link: impl FnMut(u32, E) -> Result<u32, session::InvariantError>,
    ) -> Result<u32, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"arena::relink_without",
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
        let entries = self.entries.get_mut(begin..end).ok_or(missing)?;
        let twins = self.twins.get_mut(begin..end).ok_or(missing)?;

        let mut kept = 0_u32;
        for slot in 0..=span.length {
            if slot == dropped {
                continue;
            }
            let entry = *entries.get(slot as usize).ok_or(missing)?;
            if kept != slot {
                *entries.get_mut(kept as usize).ok_or(missing)? = entry;
            }
            *twins.get_mut(kept as usize).ok_or(missing)? = link(kept, entry)?;
            kept += 1;
        }
        Ok(kept)
    }

    pub(crate) fn swap_remove_at(
        &mut self,
        line: I,
        slot: u32,
    ) -> Result<Option<(E, u32)>, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"arena::remove",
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
        let moved = *self.entries.get(begin + last).ok_or(missing)?;
        let twin = *self.twins.get(begin + last).ok_or(missing)?;
        *self.entries.get_mut(begin + idx).ok_or(missing)? = moved;
        *self.twins.get_mut(begin + idx).ok_or(missing)? = twin;
        Ok(Some((moved, twin)))
    }

    #[cold]
    #[inline(never)]
    fn relocate(&mut self, line: I, filler: E) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"arena::relocate",
        };
        let old = *self.capacities.get(line).ok_or(missing)?;
        let capacity = super::next_capacity(old);

        if self.entries.len() + capacity as usize > 2 * self.reserved + 1024 {
            self.compact(filler)?;
        }

        let (begin, end) = super::line_bounds(&self.spans, line).ok_or(missing)?;
        let start = self.entries.len();
        self.entries.extend_from_within(begin..end);
        self.entries.resize(start + capacity as usize, filler);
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

    fn compact(&mut self, filler: E) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"arena::compact",
        };

        self.scratch.clear();
        self.scratch.reserve(self.reserved);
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
            let live = self.entries.get(begin..end).ok_or(missing)?;

            span.start = u32::try_from(self.scratch.len()).map_err(|_| missing)?;
            self.scratch.extend_from_slice(live);
            self.scratch_twins
                .extend_from_slice(self.twins.get(begin..end).ok_or(missing)?);
            let spare = cap.checked_sub(span.length).ok_or(missing)?;
            let new_len = self.scratch.len() + spare as usize;
            self.scratch.resize(new_len, filler);
            self.scratch_twins.resize(new_len, 0);
        }

        std::mem::swap(&mut self.entries, &mut self.scratch);
        std::mem::swap(&mut self.twins, &mut self.scratch_twins);
        self.scratch.clear();
        self.scratch_twins.clear();
        self.reserved = self.entries.len();
        self.compactions = self.compactions.wrapping_add(1);
        Ok(())
    }

    // Packs lines contiguously in `order` so sequential sweeps stream entries from cache,
    // leaving small spare capacity on non-empty lines so updates avoid immediate relocations.
    pub(crate) fn compact_ordered(
        &mut self,
        order: impl Iterator<Item = I>,
        filler: E,
        spare: u32,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"arena::compact_ordered",
        };
        // Most lines hold a few entries, so the arena is sized once and each line copied in a loop.
        // Slots past a line's length are never read.
        let live = self
            .spans
            .values()
            .iter()
            .filter(|span| span.length > 0)
            .try_fold(0_usize, |sum, span| {
                sum.checked_add(span.length.saturating_add(spare) as usize)
            })
            .ok_or(missing)?;
        self.scratch.resize(live, filler);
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
            copy_line(&self.entries, from.clone(), &mut self.scratch, to.clone()).ok_or(missing)?;
            copy_line(&self.twins, from, &mut self.scratch_twins, to).ok_or(missing)?;
            span.start = u32::try_from(start).map_err(|_| missing)?;
            let cap = length.saturating_add(spare);
            *cap_slot = cap;
            new_reserved += cap as usize;
        }
        std::mem::swap(&mut self.entries, &mut self.scratch);
        std::mem::swap(&mut self.twins, &mut self.scratch_twins);
        self.scratch.clear();
        self.scratch_twins.clear();
        self.reserved = new_reserved;
        Ok(())
    }
}

// Copies a line. A short one is copied as a whole block where both sides have room, since a loop
// over a few entries costs more to leave than to run; the slots written past it are written again
// by the next line or never read.
#[inline]
fn copy_line<T: Copy>(
    read: &[T],
    from: Range<usize>,
    write: &mut [T],
    to: Range<usize>,
) -> Option<()> {
    const BLOCK: usize = 4;
    if from.len() <= BLOCK
        && let Some(block) = read.get(from.start..).and_then(<[T]>::first_chunk::<BLOCK>)
        && let Some(room) = write
            .get_mut(to.start..)
            .and_then(<[T]>::first_chunk_mut::<BLOCK>)
    {
        *room = *block;
        return Some(());
    }
    for (slot, &entry) in write.get_mut(to)?.iter_mut().zip(read.get(from)?) {
        *slot = entry;
    }
    Some(())
}

// Field by field, so that copying into an existing value reuses its buffers.
impl<I, E: Clone> Clone for Paired<I, E> {
    fn clone(&self) -> Paired<I, E> {
        Paired {
            spans: self.spans.clone(),
            capacities: self.capacities.clone(),
            entries: self.entries.clone(),
            twins: self.twins.clone(),
            scratch: self.scratch.clone(),
            scratch_twins: self.scratch_twins.clone(),
            reserved: self.reserved,
            compactions: self.compactions,
        }
    }

    fn clone_from(&mut self, source: &Paired<I, E>) {
        self.spans.clone_from(&source.spans);
        self.capacities.clone_from(&source.capacities);
        self.entries.clone_from(&source.entries);
        self.twins.clone_from(&source.twins);
        self.scratch.clone_from(&source.scratch);
        self.scratch_twins.clone_from(&source.scratch_twins);
        self.reserved = source.reserved;
        self.compactions = source.compactions;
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
        paired.lay_out(&capacities, 0_u32).unwrap();
        for (line, &count) in (0_u32..).zip(&pushed) {
            for turn in 0..count {
                let key = 10 * line + turn;
                paired
                    .push_twin(slot::Row::from_slot(line), key, key + 100)
                    .unwrap();
            }
        }
        // Packed twice, so the second run writes over buffers the first left behind.
        for order in [[2_u32, 0, 3, 1], [3, 1, 0, 2]] {
            paired
                .compact_ordered(order.into_iter().map(slot::Row::from_slot), 0, 2)
                .unwrap();
            for (line, &count) in (0_u32..).zip(&pushed) {
                let row = slot::Row::from_slot(line);
                let entries: Vec<u32> = (0..count).map(|turn| 10 * line + turn).collect();
                assert_eq!(paired.line(row), Some(entries.as_slice()));
                for (slot, &entry) in entries.iter().enumerate() {
                    assert_eq!(paired.twinned_at(row, slot), Some((entry, entry + 100)));
                }
            }
        }
        for line in 0_u32..4 {
            for turn in 0..3 {
                let row = slot::Row::from_slot(line);
                paired.push_twin(row, 1_000 + turn, 0).unwrap();
            }
            let row = slot::Row::from_slot(line);
            assert_eq!(
                paired.line(row).map(|entries| entries.len()),
                pushed.get(line as usize).map(|&count| count as usize + 3)
            );
        }
    }
}
