//! Global column lock-count recomputation across active working constraints.

use milp_core::{clock, problem};
use milp_model::kernel;
use std::cmp::Ordering;

use super::super as working;

/// Adds `down` and `up` locks to column `slot`.
fn add_locks(locks: &mut [kernel::structure::LockCounts], slot: usize, (down, up): (u32, u32)) {
    if let Some(lock) = locks.get_mut(slot) {
        lock.down = lock.down.saturating_add(down);
        lock.up = lock.up.saturating_add(up);
    }
}

/// Locks every column of `terms` in the directions that approach a present side.
fn lock_terms(
    locks: &mut [kernel::structure::LockCounts],
    terms: &[(u32, i64)],
    (has_lower, has_upper): (bool, bool),
) {
    if !has_lower && !has_upper {
        return;
    }
    let rising = (u32::from(has_lower), u32::from(has_upper));
    let falling = (rising.1, rising.0);
    for &(slot, a) in terms {
        match a.cmp(&0) {
            Ordering::Greater => add_locks(locks, slot as usize, rising),
            Ordering::Less => add_locks(locks, slot as usize, falling),
            Ordering::Equal => {}
        }
    }
}

/// Locks the trigger and payload columns of `ind`.
fn lock_indicator(locks: &mut [kernel::structure::LockCounts], ind: &working::WorkingIndicator) {
    let lit = ind.literal as usize;
    let (has_lower, has_upper) = (ind.lower.is_some(), ind.upper.is_some());
    let (activating, deactivating) = match ind.active_on {
        problem::constraint::ActiveOn::One => ((0, 1), (1, 0)),
        problem::constraint::ActiveOn::Zero => ((1, 0), (0, 1)),
    };
    if ind.mode.includes_if() {
        add_locks(locks, lit, activating);
        lock_terms(locks, &ind.terms, (has_lower, has_upper));
    }
    if ind.mode.includes_only_if() {
        // The converse forbids the payload while inactive, which reverses every lock.
        add_locks(locks, lit, deactivating);
        lock_terms(locks, &ind.terms, (has_upper, has_lower));
    }
}

impl working::Working {
    /// Recomputes global constraint + objective + lazy lock counts across ALL active
    /// constraints (`rows`, `indicators`, `cardinalities`) simultaneously!
    pub fn recompute_locks(&mut self, problem: &problem::Problem, clock: &mut clock::DetClock) {
        let n = self.cols.boxes.len();
        // Every live term below adds one or two lock increments; price them with the
        // per-row and per-column sweeps at the presolve `len / 4` term rate.
        let live_terms = self.compute_live_nnz();
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(
                self.form
                    .rows
                    .len()
                    .saturating_add(self.form.indicators.len())
                    .saturating_add(self.form.cardinalities.len())
                    .saturating_add(n)
                    .saturating_add(live_terms)
                    .div_ceil(4)
                    .max(1),
            )
            .unwrap_or(1),
        );
        self.cols
            .locks
            .resize(n, kernel::structure::LockCounts::default());
        self.cols
            .locks
            .fill(kernel::structure::LockCounts::default());
        let locks = &mut self.cols.locks;

        for row in self.form.rows.iter().filter(|row| row.live) {
            lock_terms(
                locks,
                &row.terms,
                (row.lower.is_some(), row.upper.is_some()),
            );
        }
        for ind in self.form.indicators.iter().filter(|ind| ind.live) {
            lock_indicator(locks, ind);
        }
        for card in self.form.cardinalities.iter().filter(|card| card.live) {
            let directions = match card.sense {
                problem::constraint::CardinalitySense::AtMost => (0, 1),
                problem::constraint::CardinalitySense::AtLeast => (1, 0),
                problem::constraint::CardinalitySense::Equal => (1, 1),
            };
            for &slot in &card.columns {
                add_locks(locks, slot as usize, directions);
            }
        }
        for fam in problem.families().iter() {
            for &col in fam.support().iter().chain(fam.owned().iter()) {
                let directions = fam.locks(col).map_or((1, 1), |l| (l.down(), l.up()));
                add_locks(locks, col.slot(), directions);
            }
        }
    }
}
