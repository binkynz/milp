//! Global column lock-count recomputation across active working constraints.

use milp_core::{clock, problem};
use milp_model::kernel;

use super::super as working;

impl working::Working {
    /// Recomputes global constraint + objective + lazy lock counts across ALL active
    /// constraints (`rows`, `indicators`, `cardinalities`) simultaneously!
    pub fn recompute_locks(&mut self, problem: &problem::Problem, clock: &mut clock::DetClock) {
        let n = self.cols.boxes.len();
        // Every live term below adds one or two lock increments; price them with the
        // per-row and per-column sweeps at the presolve `len / 4` term rate.
        let live_terms = self
            .form
            .rows
            .iter()
            .filter(|row| row.live)
            .map(|row| row.terms.len())
            .chain(
                self.form
                    .indicators
                    .iter()
                    .filter(|ind| ind.live)
                    .map(|ind| ind.terms.len().saturating_add(1)),
            )
            .chain(
                self.form
                    .cardinalities
                    .iter()
                    .filter(|card| card.live)
                    .map(|card| card.columns.len()),
            )
            .fold(0_usize, usize::saturating_add);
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

        for row in &self.form.rows {
            if !row.live {
                continue;
            }
            let has_upper = row.upper.is_some();
            let has_lower = row.lower.is_some();
            if !has_upper && !has_lower {
                continue;
            }
            for &(slot, a) in &row.terms {
                let Some(lock) = locks.get_mut(slot as usize) else {
                    continue;
                };
                if has_upper {
                    if a > 0 {
                        lock.up = lock.up.saturating_add(1);
                    } else if a < 0 {
                        lock.down = lock.down.saturating_add(1);
                    }
                }
                if has_lower {
                    if a > 0 {
                        lock.down = lock.down.saturating_add(1);
                    } else if a < 0 {
                        lock.up = lock.up.saturating_add(1);
                    }
                }
            }
        }

        // Native indicators lock BOTH their trigger literal AND their payload variables!
        for ind in &self.form.indicators {
            if !ind.live {
                continue;
            }
            let lit = ind.literal as usize;
            let has_upper = ind.upper.is_some();
            let has_lower = ind.lower.is_some();
            if ind.mode.includes_if() {
                if let Some(lock) = locks.get_mut(lit) {
                    match ind.active_on {
                        problem::constraint::ActiveOn::One => {
                            lock.up = lock.up.saturating_add(1);
                        }
                        problem::constraint::ActiveOn::Zero => {
                            lock.down = lock.down.saturating_add(1);
                        }
                    }
                }
                if has_upper || has_lower {
                    for &(slot, a) in &ind.terms {
                        let Some(lock) = locks.get_mut(slot as usize) else {
                            continue;
                        };
                        if has_upper {
                            if a > 0 {
                                lock.up = lock.up.saturating_add(1);
                            } else if a < 0 {
                                lock.down = lock.down.saturating_add(1);
                            }
                        }
                        if has_lower {
                            if a > 0 {
                                lock.down = lock.down.saturating_add(1);
                            } else if a < 0 {
                                lock.up = lock.up.saturating_add(1);
                            }
                        }
                    }
                }
            }
            if ind.mode.includes_only_if() {
                // Converse: violating active_on forbids payload -> reverses literal & payload locks!
                if let Some(lock) = locks.get_mut(lit) {
                    match ind.active_on {
                        problem::constraint::ActiveOn::One => {
                            lock.down = lock.down.saturating_add(1);
                        }
                        problem::constraint::ActiveOn::Zero => {
                            lock.up = lock.up.saturating_add(1);
                        }
                    }
                }
                if has_upper || has_lower {
                    for &(slot, a) in &ind.terms {
                        let Some(lock) = locks.get_mut(slot as usize) else {
                            continue;
                        };
                        if has_upper {
                            if a > 0 {
                                lock.down = lock.down.saturating_add(1);
                            } else if a < 0 {
                                lock.up = lock.up.saturating_add(1);
                            }
                        }
                        if has_lower {
                            if a > 0 {
                                lock.up = lock.up.saturating_add(1);
                            } else if a < 0 {
                                lock.down = lock.down.saturating_add(1);
                            }
                        }
                    }
                }
            }
        }

        for card in &self.form.cardinalities {
            if !card.live {
                continue;
            }
            match card.sense {
                problem::constraint::CardinalitySense::AtMost => {
                    for &slot in &card.columns {
                        if let Some(lock) = locks.get_mut(slot as usize) {
                            lock.up = lock.up.saturating_add(1);
                        }
                    }
                }
                problem::constraint::CardinalitySense::AtLeast => {
                    for &slot in &card.columns {
                        if let Some(lock) = locks.get_mut(slot as usize) {
                            lock.down = lock.down.saturating_add(1);
                        }
                    }
                }
                problem::constraint::CardinalitySense::Equal => {
                    for &slot in &card.columns {
                        if let Some(lock) = locks.get_mut(slot as usize) {
                            lock.up = lock.up.saturating_add(1);
                            lock.down = lock.down.saturating_add(1);
                        }
                    }
                }
            }
        }

        for fam in problem.families().iter() {
            for &col in fam.support().iter().chain(fam.owned().iter()) {
                let (l_down, l_up) = fam
                    .locks(col)
                    .map_or((1_u32, 1_u32), |l| (l.down(), l.up()));
                if let Some(lock) = locks.get_mut(col.slot()) {
                    lock.down = lock.down.saturating_add(l_down);
                    lock.up = lock.up.saturating_add(l_up);
                }
            }
        }
    }
}
