//! Growable per-line entry arena with spare slots and automatic compaction, because factorisation and updates reuse line storage across pivots.

pub(crate) mod paired;

use milp_core::index;

use crate::session;

const MINIMUM_CAPACITY: u32 = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Span {
    start: u32,
    length: u32,
}

fn line_bounds<I: index::Key>(spans: &index::Vec<I, Span>, line: I) -> Option<(usize, usize)> {
    let span = spans.get(line)?;
    let begin = span.start as usize;

    Some((begin, begin + span.length as usize))
}

// Places empty lines back to back with the given capacities, returning the slots they take.
fn lay_out_spans<I: index::Key>(
    spans: &mut index::Vec<I, Span>,
    held: &mut index::Vec<I, u32>,
    capacities: &index::Vec<I, u32>,
) -> Result<usize, session::InvariantError> {
    let misshapen = session::InvariantError {
        at: "arena::lay_out",
    };
    if spans.count() != capacities.count() || held.count() != capacities.count() {
        return Err(misshapen);
    }
    let mut start = 0_u32;
    for ((span, held), &capacity) in spans
        .values_mut()
        .iter_mut()
        .zip(held.values_mut())
        .zip(capacities.values())
    {
        *span = Span { start, length: 0 };
        *held = capacity;
        start = start.checked_add(capacity).ok_or(misshapen)?;
    }
    Ok(start as usize)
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

    // Lays the emptied lines out back to back with the given capacities, so loading a known shape
    // neither relocates a line nor leaves holes between lines.
    pub(crate) fn lay_out(
        &mut self,
        capacities: &index::Vec<I, u32>,
        filler: E,
    ) -> Result<(), session::InvariantError> {
        self.reserved = lay_out_spans(&mut self.spans, &mut self.capacities, capacities)?;
        self.entries.clear();
        self.entries.resize(self.reserved, filler);
        Ok(())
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

    #[inline]
    pub(crate) fn push(&mut self, line: I, entry: E) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: "arena::push" };
        let cap = *self.capacities.get(line).ok_or(missing)?;
        let span = self.spans.get_mut(line).ok_or(missing)?;
        if span.length < cap {
            let start = span.start as usize;
            let length = span.length as usize;
            *self.entries.get_mut(start + length).ok_or(missing)? = entry;
            span.length += 1;
            return Ok(());
        }
        self.relocate(line, entry)?;
        let span = self.spans.get_mut(line).ok_or(missing)?;
        let start = span.start as usize;
        let length = span.length as usize;
        *self.entries.get_mut(start + length).ok_or(missing)? = entry;
        span.length += 1;
        Ok(())
    }

    // Swaps the entry in `slot` with the line's last entry if `matches` holds, drops it, and
    // returns `(removed, moved)`. Leaves the arena untouched when `matches` returns false.
    #[inline]
    pub(crate) fn swap_remove_if(
        &mut self,
        line: I,
        slot: u32,
        matches: impl FnOnce(E) -> bool,
    ) -> Result<(E, Option<E>), session::InvariantError> {
        let missing = session::InvariantError {
            at: "arena::remove",
        };
        let span = self.spans.get_mut(line).ok_or(missing)?;
        let begin = span.start as usize;
        let length = span.length as usize;
        let idx = slot as usize;
        let last = length.checked_sub(1).ok_or(missing)?;
        if idx > last {
            return Err(missing);
        }
        let entries = self.entries.get_mut(begin..begin + length).ok_or(missing)?;
        let removed = *entries.get(idx).ok_or(missing)?;
        if !matches(removed) {
            return Err(missing);
        }
        span.length -= 1;
        if idx == last {
            return Ok((removed, None));
        }
        let moved = *entries.get(last).ok_or(missing)?;
        if let Some(dst) = entries.get_mut(idx) {
            *dst = moved;
        }
        Ok((removed, Some(moved)))
    }

    // Swaps the entry in `slot` with the line's last entry and drops it.
    pub(crate) fn remove_at(&mut self, line: I, slot: u32) -> Result<E, session::InvariantError> {
        self.swap_remove_if(line, slot, |_| true)
            .map(|(removed, _)| removed)
    }

    fn bounds(&self, line: I) -> Option<(usize, usize)> {
        line_bounds(&self.spans, line)
    }

    #[cold]
    #[inline(never)]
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

#[cfg(test)]
mod tests {
    use milp_core::index::{self, Key as _};

    use crate::slot;

    fn capacities(lengths: &[u32]) -> index::Vec<slot::Row, u32> {
        let mut capacities = index::Vec::new();
        for &length in lengths {
            capacities.push(length);
        }
        capacities
    }

    #[test]
    fn lines_laid_out_hold_their_entries_and_grow_past_their_room() {
        let room = [2_u32, 0, 1, 3];
        let pushed = [5_u32, 3, 1, 0];
        let mut laid = super::Arena::new();
        let mut grown = super::Arena::new();
        laid.reset(4);
        grown.reset(4);
        laid.lay_out(&capacities(&room), 0_u32).unwrap();
        assert!(laid.lay_out(&capacities(&[1, 1]), 0).is_err());
        for turn in 0_u32..5 {
            for (line, &count) in (0_u32..).zip(&pushed) {
                if turn < count {
                    laid.push(slot::Row::from_slot(line), 10 * line + turn)
                        .unwrap();
                    grown
                        .push(slot::Row::from_slot(line), 10 * line + turn)
                        .unwrap();
                }
            }
        }
        for line in (0_u32..4).map(slot::Row::from_slot) {
            assert_eq!(laid.line(line), grown.line(line));
        }
    }
}
