//! Incremental primal update for bound changes via one FTRAN over net-moved nonbasics.
//!
//! Extended to bound changes made between solves: distinct nonbasic moves are coalesced as `(origin, current)` so cancelling moves drop out, and basic box changes are recorded apart so they never count against the nonbasic FTRAN limit and skip FTRAN entirely when no nonbasic moved; `Tracking` decides when the record is lost and x_B is recomputed.
//!
//! # References
//!
//! - Robert E. Bixby (2002). Solving real-world linear programs: a decade and more of progress. Operations Research 50(1):3-15.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use milp_core::index::{self, Key as _};

use crate::sparse::scattered;
use crate::state::{cost, domain, partition};
use crate::{counter, session, slot};

#[derive(Debug, PartialEq)]
pub(crate) struct Primal {
    x: index::Vec<slot::Var, f64>,
    finiteness: Finiteness,
}

// Whether every value x has held is finite. A sum that leaves out the variables of zero working
// cost is exact only then: zero times an infinite or NaN value is NaN, which the full sum keeps.
// Once a non-finite value is written the flag stays, since nothing tracks when it is gone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Finiteness {
    Finite,
    NonFinite,
}

// What changed since x_B was last brought in line with the nonbasics: each distinct nonbasic
// whose value moved, kept as (origin, current) so cancelling moves drop out and repeated moves
// combine into one net delta, and each basic whose box changed, which only needs CHUZR to
// re-check its bounds without moving x_B. A new basis or a new row cannot be described this way,
// and past `limit` net-moved nonbasics recomputing x_B is cheaper, so the record is then lost.
// Both lists are kept in variable order; changes mostly arrive in it.
#[derive(Debug, PartialEq)]
pub(crate) struct Moved {
    nonbasics: Vec<(slot::Var, (f64, f64))>,
    basics: Vec<slot::Var>,
    tracking: Tracking,
    limit: usize,
}

// Whether the record of moves since x_B was last brought in line still describes every change,
// or something it cannot describe happened and x_B must be recomputed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tracking {
    Tracked,
    Lost,
}

impl Primal {
    // The entries a copy of x writes: one per variable.
    pub(crate) fn footprint(&self) -> u64 {
        counter::copied([self.x.len()])
    }

    pub(crate) fn new(vars: u32) -> Primal {
        let mut x = index::Vec::new();
        x.fill(vars, 0.0);

        Primal {
            x,
            finiteness: Finiteness::Finite,
        }
    }

    // A new variable starts at 0; a basic one gets its value from the next solve's prologue.
    pub(crate) fn append(&mut self) {
        self.x.push(0.0);
    }

    pub(crate) fn value(&self, var: slot::Var) -> Result<f64, session::InvariantError> {
        self.x.get(var).copied().ok_or(session::InvariantError {
            at: &"primal::value",
        })
    }

    pub(crate) fn set(
        &mut self,
        var: slot::Var,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        let slot = self
            .x
            .get_mut(var)
            .ok_or(session::InvariantError { at: &"primal::set" })?;

        *slot = value;
        if !value.is_finite() {
            self.finiteness = Finiteness::NonFinite;
        }
        Ok(())
    }

    // Moves every nonbasic onto the bound its side names: +1 the lower, -1 the upper, 0 a basic.
    pub(crate) fn settle(
        &mut self,
        sides: &[i8],
        boxes: &[domain::Scaled],
    ) -> Result<(), session::InvariantError> {
        let values = self.x.values_mut();
        if sides.len() != values.len() || boxes.len() != values.len() {
            return Err(session::InvariantError {
                at: &"primal::settle",
            });
        }
        let mut finite = true;
        for ((value, &side), bounds) in values.iter_mut().zip(sides).zip(boxes) {
            // Sides follow no pattern a processor can predict, so a basic's value is written back.
            let rest = if side > 0 { bounds.lower } else { bounds.upper };
            let basic = u64::from(side == 0).wrapping_neg();
            *value = f64::from_bits((value.to_bits() & basic) | (rest.to_bits() & !basic));
            finite &= (side == 0) | rest.is_finite();
        }
        if !finite {
            self.finiteness = Finiteness::NonFinite;
        }
        Ok(())
    }

    pub(crate) fn add(
        &mut self,
        var: slot::Var,
        delta: f64,
    ) -> Result<(), session::InvariantError> {
        let slot = self
            .x
            .get_mut(var)
            .ok_or(session::InvariantError { at: &"primal::add" })?;

        *slot += delta;
        if !slot.is_finite() {
            self.finiteness = Finiteness::NonFinite;
        }
        Ok(())
    }

    pub(crate) fn finiteness(&self) -> Finiteness {
        self.finiteness
    }

    pub(crate) fn values(&self) -> &[f64] {
        self.x.values()
    }

    pub(crate) fn dot(&self, costs: &[f64]) -> f64 {
        costs
            .iter()
            .zip(self.x.values())
            .map(|(cost, value)| cost * value)
            .sum()
    }

    // The same sum over the support alone, in the same order. Every term left out is a zero
    // cost times a finite value, a zero, and adding a zero changes a sum at most in the sign of
    // a zero sum, which no comparison sees; the caller makes sure every value is finite.
    pub(crate) fn dot_over(
        &self,
        costs: &[f64],
        support: &cost::Support,
    ) -> Result<f64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"primal::dot_over",
        };
        let x_values = self.x.values();
        let mut total = 0.0;
        let mut c_chunks = costs.chunks(u64::BITS as usize);
        let mut x_chunks = x_values.chunks(u64::BITS as usize);

        for &word in support.words() {
            let c_chunk = c_chunks.next();
            let x_chunk = x_chunks.next();
            if word == 0 {
                continue;
            }
            let (Some(c_chunk), Some(x_chunk)) = (c_chunk, x_chunk) else {
                return Err(missing);
            };
            if word.count_ones() >= 16 {
                if c_chunk.len() != x_chunk.len() {
                    return Err(missing);
                }
                for (&cost, &value) in c_chunk.iter().zip(x_chunk) {
                    total += cost * value;
                }
                continue;
            }
            let mut rest = word;
            while rest != 0 {
                let bit = rest.trailing_zeros() as usize;
                rest &= rest - 1;
                let cost = c_chunk.get(bit).ok_or(missing)?;
                let value = x_chunk.get(bit).ok_or(missing)?;
                total += cost * value;
            }
        }
        Ok(total)
    }

    pub(crate) fn load(
        &mut self,
        solved: &scattered::Scattered<slot::Position>,
        partition: &partition::Partition,
    ) -> Result<(), session::InvariantError> {
        for slot in 0..partition.rows() {
            let position = slot::Position::from_slot(slot);
            let value = solved.value(position).ok_or(session::InvariantError {
                at: &"primal::load",
            })?;

            self.set(partition.basic_at(position)?, value)?;
        }
        Ok(())
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Primal {
    fn clone(&self) -> Primal {
        Primal {
            x: self.x.clone(),
            finiteness: self.finiteness,
        }
    }

    fn clone_from(&mut self, source: &Primal) {
        self.x.clone_from(&source.x);
        self.finiteness = source.finiteness;
    }
}

impl Moved {
    // Recomputing x_B costs about as much as a solve over this share of the rows' columns.
    const SHARE: usize = 8;

    // The entries a copy of the record writes: each net-moved nonbasic and each boxed basic.
    pub(crate) fn footprint(&self) -> u64 {
        counter::copied([self.nonbasics.len(), self.basics.len()])
    }

    // Lost from the start: x_B has never been computed.
    pub(crate) fn new(rows: u32) -> Moved {
        Moved {
            nonbasics: Vec::new(),
            basics: Vec::new(),
            tracking: Tracking::Lost,
            limit: Moved::limit(rows),
        }
    }

    // Records a nonbasic moving from `before` to `after`. Repeated moves on the same variable
    // keep its original value so an undo back to it removes the entry with zero drift; only
    // distinct net-moved nonbasics count against the FTRAN threshold.
    pub(crate) fn record_nonbasic(&mut self, var: slot::Var, before: f64, after: f64) {
        if self.tracking == Tracking::Lost || before == after {
            return;
        }
        let at = self.nonbasics.partition_point(|&(held, _)| held < var);
        if let Some((_, (origin, current))) =
            self.nonbasics.get_mut(at).filter(|(held, _)| *held == var)
        {
            if after == *origin {
                self.nonbasics.remove(at);
            } else {
                *current = after;
            }
            return;
        }
        if self.nonbasics.len() >= self.limit {
            self.lose();
            return;
        }

        self.nonbasics.insert(at, (var, (before, after)));
    }

    // Records a basic whose box changed: x_B does not move, so this never counts against the
    // nonbasic FTRAN limit and never loses tracking.
    pub(crate) fn record_basic(&mut self, var: slot::Var) {
        if self.tracking == Tracking::Lost {
            return;
        }

        if self.basics.last().is_none_or(|&last| last < var) {
            self.basics.push(var);
        } else if let Err(at) = self.basics.binary_search(&var) {
            self.basics.insert(at, var);
        }
    }

    pub(crate) fn lose(&mut self) {
        self.nonbasics.clear();
        self.basics.clear();
        self.tracking = Tracking::Lost;
    }

    // x_B is in line with the nonbasics again.
    pub(crate) fn settle(&mut self) {
        self.nonbasics.clear();
        self.basics.clear();
        self.tracking = Tracking::Tracked;
    }

    // A row more: lost, since the new logical's value is not known yet.
    pub(crate) fn grow(&mut self, rows: u32) {
        self.limit = Moved::limit(rows);
        self.lose();
    }

    pub(crate) fn tracking(&self) -> Tracking {
        self.tracking
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.nonbasics.is_empty() && self.basics.is_empty()
    }

    pub(crate) fn has_nonbasics(&self) -> bool {
        !self.nonbasics.is_empty()
    }

    // True if any tracked nonbasic move jumps sharply in magnitude, risking catastrophic
    // cancellation under incremental `ftran_moved` updates or subsequent pivots.
    pub(crate) fn has_large_jump(&self, factor: f64) -> bool {
        self.nonbasics.iter().any(|&(_, (origin, current))| {
            let delta = (current - origin).abs();
            let limit = factor * (1.0 + origin.abs().min(current.abs()));
            !delta.is_finite() || !limit.is_finite() || delta > limit
        })
    }

    // Net-moved nonbasics in variable order, each with its delta from the last settled value.
    pub(crate) fn nonbasics(&self) -> impl Iterator<Item = (slot::Var, f64)> + '_ {
        self.nonbasics
            .iter()
            .map(|&(var, (origin, current))| (var, current - origin))
    }

    // Basics whose own boxes changed since the last settle, in variable order.
    pub(crate) fn basics(&self) -> impl Iterator<Item = slot::Var> + '_ {
        self.basics.iter().copied()
    }

    pub(crate) fn limit(rows: u32) -> usize {
        (rows as usize / Moved::SHARE).max(1)
    }
}

// Field by field, so that copying into an existing value reuses its state cleanly.
impl Clone for Moved {
    fn clone(&self) -> Moved {
        Moved {
            nonbasics: self.nonbasics.clone(),
            basics: self.basics.clone(),
            tracking: self.tracking,
            limit: self.limit,
        }
    }

    fn clone_from(&mut self, source: &Moved) {
        self.nonbasics.clone_from(&source.nonbasics);
        self.basics.clone_from(&source.basics);
        self.tracking = source.tracking;
        self.limit = source.limit;
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::slot;
    use crate::state::domain;

    #[test]
    fn settling_moves_nonbasics_alone_and_notes_an_infinite_bound() {
        let bounds = |lower, upper| domain::Scaled { lower, upper };
        let boxes = [
            bounds(1.0, 2.0),
            bounds(3.0, f64::INFINITY),
            bounds(f64::NEG_INFINITY, 4.0),
        ];
        let mut primal = super::Primal::new(3);

        primal.settle(&[1, 0, -1], &boxes).unwrap();
        assert_eq!(primal.x.values(), [1.0, 0.0, 4.0]);
        assert_eq!(primal.finiteness, super::Finiteness::Finite);

        primal.settle(&[-1, -1, 0], &boxes).unwrap();
        assert_eq!(primal.x.values(), [2.0, f64::INFINITY, 4.0]);
        assert_eq!(primal.finiteness, super::Finiteness::NonFinite);

        assert!(primal.settle(&[1, 1], &boxes).is_err());
    }

    #[test]
    fn moved_has_large_jump_detects_cancellation_risk() {
        let mut moved = super::Moved::new(16);
        assert!(!moved.has_large_jump(1.0e4));

        // Moderate move within tolerance does not trigger recompute.
        moved
            .nonbasics
            .push((slot::Var::from_slot(0), (1.0, 100.0)));
        assert!(!moved.has_large_jump(1.0e4));

        // Large jump relative to `1.0 + min(|origin|, |current|)` triggers recompute.
        moved
            .nonbasics
            .push((slot::Var::from_slot(1), (0.0, 1.0e5)));
        assert!(moved.has_large_jump(1.0e4));

        // Non-finite delta always triggers recompute.
        moved.nonbasics.clear();
        moved
            .nonbasics
            .push((slot::Var::from_slot(2), (0.0, f64::INFINITY)));
        assert!(moved.has_large_jump(1.0e4));
    }

    #[test]
    fn moves_recorded_in_any_order_are_kept_in_variable_order() {
        let mut moved = super::Moved::new(80);
        moved.settle();
        for slot in [7_u32, 2, 9, 2, 0, 7] {
            moved.record_basic(slot::Var::from_slot(slot));
            moved.record_nonbasic(slot::Var::from_slot(slot), 1.0, 3.0);
        }
        // Moving back to where it was takes a variable off the record.
        moved.record_nonbasic(slot::Var::from_slot(2), 3.0, 1.0);

        let basics: Vec<_> = moved.basics().map(|var| var.slot()).collect();
        let nonbasics: Vec<_> = moved
            .nonbasics()
            .map(|(var, delta)| (var.slot(), delta))
            .collect();
        assert_eq!(basics, [0, 2, 7, 9]);
        assert_eq!(nonbasics, [(0, 2.0), (7, 2.0), (9, 2.0)]);
    }
}
