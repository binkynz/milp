//! Gaussian elimination mod 2 for {0,1/2}-cuts.
//!
//! # References
//!
//! - Arie M. C. A. Koster, Adrian Zymolka, Manuel Kutschka (2009). Algorithms to separate {0,½}-Chvátal-Gomory cuts. Algorithmica 55(2):375-391.
//! - Alberto Caprara, Matteo Fischetti (1996). {0,½}-Chvátal-Gomory cuts. Mathematical Programming 74(3):221-235.

use std::collections::BTreeSet;

use crate::control::{job, tally};
use crate::cut::parity;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Elimination {
    system: Vec<parity::Parity>,
    slacks: Vec<f64>,
    distances: Vec<f64>,
    uneliminated: Vec<f64>,
}

impl Elimination {
    #[cfg(test)]
    pub(crate) fn new(
        system: Vec<parity::Parity>,
        slacks: Vec<f64>,
        distances: Vec<f64>,
    ) -> Elimination {
        let len = system.len();
        Elimination::with_uneliminated(system, slacks, distances, vec![0.0; len])
    }

    pub(crate) fn with_uneliminated(
        system: Vec<parity::Parity>,
        slacks: Vec<f64>,
        distances: Vec<f64>,
        uneliminated: Vec<f64>,
    ) -> Elimination {
        Elimination {
            system,
            slacks,
            distances,
            uneliminated,
        }
    }

    pub(crate) fn sets(
        self,
        limit: usize,
        pace: &mut job::Pace,
    ) -> (Option<BTreeSet<Vec<parity::Base>>>, u64) {
        let mut found = self.violated(&self.system, BTreeSet::new(), limit);
        let mut pivoted: BTreeSet<usize> = BTreeSet::new();
        let mut system = self.system.clone();
        let rows = self.system.len() as u64;
        let mut read: u64 = 0;
        if pace.step(tally::Tally::default(), 0) != job::Verdict::Go {
            return (None, read);
        }

        let mut order: Vec<(usize, usize)> = (0..self.distances.len())
            .map(|slot| {
                let col = parity::Slot::new(slot);
                let degree = system.iter().filter(|row| row.has(col)).count();
                (slot, degree)
            })
            .collect();
        order.sort_by(|&(left_slot, left_deg), &(right_slot, right_deg)| {
            let left_dist = self.distances.get(left_slot).copied().unwrap_or(0.0);
            let right_dist = self.distances.get(right_slot).copied().unwrap_or(0.0);
            left_deg
                .cmp(&right_deg)
                .then_with(|| right_dist.total_cmp(&left_dist))
                .then_with(|| left_slot.cmp(&right_slot))
        });

        for (slot, _) in order {
            let column = parity::Slot::new(slot);
            read = read.saturating_add(rows);
            let mut incident = 0_usize;
            let mut best: Option<(usize, f64)> = None;
            for (at, combination) in system.iter().enumerate() {
                if !pivoted.contains(&at) && combination.has(column) {
                    incident += 1;
                    let cost = self.cost(combination);
                    if best.is_none_or(|(_, best_cost)| {
                        cost.total_cmp(&best_cost) == std::cmp::Ordering::Less
                    }) {
                        best = Some((at, cost));
                    }
                }
            }
            if incident >= 2
                && let Some((at, _)) = best
                && let Some(pivot) = system.get(at).cloned()
            {
                pivoted.insert(at);
                for (other, combination) in system.iter_mut().enumerate() {
                    if other != at && combination.has(column) {
                        *combination = combination.plus(&pivot);
                    }
                }
                found = self.violated(&system, found, limit);
            }
            if pace.step(tally::Tally::separation(rows), rows) != job::Verdict::Go {
                return (None, read);
            }
        }

        (Some(found), read)
    }

    fn violated(
        &self,
        system: &[parity::Parity],
        found: BTreeSet<Vec<parity::Base>>,
        limit: usize,
    ) -> BTreeSet<Vec<parity::Base>> {
        system
            .iter()
            .filter(|combination| {
                combination.remainder() == parity::Remainder::Odd
                    && self.cost(combination) < 1.0 - 1e-6
            })
            .fold(found, |mut found, combination| {
                if found.len() < limit {
                    found.insert(combination.rows().collect());
                }
                found
            })
    }

    fn cost(&self, combination: &parity::Parity) -> f64 {
        let rows: f64 = combination
            .rows()
            .map(|row| {
                self.slacks.get(row.get()).copied().unwrap_or(0.0)
                    + self.uneliminated.get(row.get()).copied().unwrap_or(0.0)
            })
            .sum();
        let columns: f64 = combination
            .columns()
            .map(|column| self.distances.get(column.get()).copied().unwrap_or(1.0))
            .sum();

        rows + columns
    }
}

#[cfg(test)]
mod tests {
    use crate::control::{self, job, tally, work};
    use crate::cut::{elimination, parity};
    use crate::testing::rng;

    const ROWS: usize = 64;
    const COLUMNS: usize = 64;

    fn elimination(seed: u64) -> elimination::Elimination {
        let mut rng = rng::Rng::new(seed, 0xE11A);
        let shape = parity::Shape::new(ROWS, COLUMNS);
        let system = (0..ROWS)
            .map(|at| {
                let columns: Vec<parity::Slot> = (0..COLUMNS)
                    .filter(|_| rng.range(0, 2) == 1)
                    .map(parity::Slot::new)
                    .collect();
                let right = i128::from(rng.range(0, 2) == 1);
                parity::Parity::new(
                    parity::Base::new(at),
                    &columns,
                    parity::Remainder::of(right),
                    shape,
                )
            })
            .collect();
        let slacks = (0..ROWS).map(|_| rng.uniform(0.0, 0.3)).collect();
        let distances = (0..COLUMNS).map(|_| rng.uniform(0.0, 0.3)).collect();

        elimination::Elimination::new(system, slacks, distances)
    }

    fn sets(
        seed: u64,
        job: Option<&job::Job>,
    ) -> (
        (Option<std::collections::BTreeSet<Vec<parity::Base>>>, u64),
        (Option<work::Units>, Option<work::Units>),
    ) {
        let mut pace = job::Pace::new(
            job,
            control::Point::RootRound,
            work::Grain::new(work::Units::new(1), work::Units::new(1)),
        );
        let found = elimination(seed).sets(16, &mut pace);
        pace.did();
        let before = job.and_then(job::Job::measured_done);
        if let Some(job) = job {
            job.count(tally::Tally::separation(found.1));
        }

        (found, (before, job.and_then(job::Job::measured_done)))
    }

    #[test]
    fn the_rows_an_elimination_counts_are_those_its_pace_metered_whole_or_stopped() {
        let whole = (ROWS * COLUMNS) as u64;
        for seed in 0..20 {
            let ((alone, read), _) = sets(seed, None);
            assert!(alone.is_some(), "seed {seed}");
            assert_eq!(read, whole, "seed {seed}");

            let off = job::Job::new(work::Limit::Off, None);
            assert_eq!(
                sets(seed, Some(&off)).0,
                (alone.clone(), whole),
                "seed {seed}"
            );

            let far = job::Job::new(work::Limit::At(work::Units::new(u64::MAX / 4)), None);
            let (found, (before, after)) = sets(seed, Some(&far));
            assert_eq!(found, (alone, whole), "seed {seed}");
            assert_eq!(before, after, "seed {seed}");
            assert!(far.gap().checks() > 0, "seed {seed}");

            let near = job::Job::new(work::Limit::At(work::Units::new(1)), None);
            let ((stopped, read), (before, after)) = sets(seed, Some(&near));
            assert!(stopped.is_none(), "seed {seed}");
            assert!(read > 0 && read < whole, "seed {seed}: {read}");
            assert_eq!(read % ROWS as u64, 0, "seed {seed}: {read}");
            assert_eq!(before, after, "seed {seed}");

            let reached = job::Job::new(work::Limit::At(work::Units::new(0)), None);
            reached.at(control::Point::Entry);
            assert_eq!(sets(seed, Some(&reached)).0, (None, 0), "seed {seed}");
        }
    }
}
