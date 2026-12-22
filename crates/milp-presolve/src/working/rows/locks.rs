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
        let mut down = vec![0_u32; n];
        let mut up = vec![0_u32; n];

        for row in &self.form.rows {
            if !row.live {
                continue;
            }
            for &(slot, a) in &row.terms {
                let idx = slot as usize;
                if row.upper.is_some() {
                    if a > 0 {
                        if let Some(u) = up.get_mut(idx) {
                            *u = u.saturating_add(1);
                        }
                    } else if a < 0
                        && let Some(d) = down.get_mut(idx)
                    {
                        *d = d.saturating_add(1);
                    }
                }
                if row.lower.is_some() {
                    if a > 0 {
                        if let Some(d) = down.get_mut(idx) {
                            *d = d.saturating_add(1);
                        }
                    } else if a < 0
                        && let Some(u) = up.get_mut(idx)
                    {
                        *u = u.saturating_add(1);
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
            if ind.mode.includes_if() {
                match ind.active_on {
                    problem::constraint::ActiveOn::One => {
                        if let Some(u) = up.get_mut(lit) {
                            *u = u.saturating_add(1);
                        }
                    }
                    problem::constraint::ActiveOn::Zero => {
                        if let Some(d) = down.get_mut(lit) {
                            *d = d.saturating_add(1);
                        }
                    }
                }
                for &(slot, a) in &ind.terms {
                    let idx = slot as usize;
                    if ind.upper.is_some() {
                        if a > 0 {
                            if let Some(u) = up.get_mut(idx) {
                                *u = u.saturating_add(1);
                            }
                        } else if a < 0
                            && let Some(d) = down.get_mut(idx)
                        {
                            *d = d.saturating_add(1);
                        }
                    }
                    if ind.lower.is_some() {
                        if a > 0 {
                            if let Some(d) = down.get_mut(idx) {
                                *d = d.saturating_add(1);
                            }
                        } else if a < 0
                            && let Some(u) = up.get_mut(idx)
                        {
                            *u = u.saturating_add(1);
                        }
                    }
                }
            }
            if ind.mode.includes_only_if() {
                // Converse: violating active_on forbids payload -> reverses literal & payload locks!
                match ind.active_on {
                    problem::constraint::ActiveOn::One => {
                        if let Some(d) = down.get_mut(lit) {
                            *d = d.saturating_add(1);
                        }
                    }
                    problem::constraint::ActiveOn::Zero => {
                        if let Some(u) = up.get_mut(lit) {
                            *u = u.saturating_add(1);
                        }
                    }
                }
                for &(slot, a) in &ind.terms {
                    let idx = slot as usize;
                    if ind.upper.is_some() {
                        if a > 0 {
                            if let Some(d) = down.get_mut(idx) {
                                *d = d.saturating_add(1);
                            }
                        } else if a < 0
                            && let Some(u) = up.get_mut(idx)
                        {
                            *u = u.saturating_add(1);
                        }
                    }
                    if ind.lower.is_some() {
                        if a > 0 {
                            if let Some(u) = up.get_mut(idx) {
                                *u = u.saturating_add(1);
                            }
                        } else if a < 0
                            && let Some(d) = down.get_mut(idx)
                        {
                            *d = d.saturating_add(1);
                        }
                    }
                }
            }
        }

        for card in &self.form.cardinalities {
            if !card.live {
                continue;
            }
            for &slot in &card.columns {
                let idx = slot as usize;
                match card.sense {
                    problem::constraint::CardinalitySense::AtMost => {
                        if let Some(u) = up.get_mut(idx) {
                            *u = u.saturating_add(1);
                        }
                    }
                    problem::constraint::CardinalitySense::AtLeast => {
                        if let Some(d) = down.get_mut(idx) {
                            *d = d.saturating_add(1);
                        }
                    }
                    problem::constraint::CardinalitySense::Equal => {
                        if let Some(u) = up.get_mut(idx) {
                            *u = u.saturating_add(1);
                        }
                        if let Some(d) = down.get_mut(idx) {
                            *d = d.saturating_add(1);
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
                let idx = col.slot();
                if let Some(d) = down.get_mut(idx) {
                    *d = d.saturating_add(l_down);
                }
                if let Some(u) = up.get_mut(idx) {
                    *u = u.saturating_add(l_up);
                }
            }
        }

        self.cols.locks = down
            .into_iter()
            .zip(up)
            .map(|(d, u)| kernel::structure::LockCounts { down: d, up: u })
            .collect();
    }
}
