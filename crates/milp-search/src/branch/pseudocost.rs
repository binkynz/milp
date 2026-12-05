//! Cross-level pseudocost tables for reliability branching and plunge estimates.
//!
//! # References
//!
//! - M. Bénichou, J. M. Gauthier, P. Girodet, G. Hentges, G. Ribière, O. Vincent (1971). Experiments in mixed-integer linear programming. Mathematical Programming 1(1):76-94.
//! - J. T. Linderoth, M. W. P. Savelsbergh (1999). A computational study of search strategies for mixed integer programming. INFORMS Journal on Computing 11(2):173-187.

use milp_core::lp::column;

use crate::tree::settings;
use crate::{branch, node};

/// Per-column down and up pseudocost estimates carried across lexicographic levels.
///
/// Unobserved columns fall back to the aggregate side mean across all observed columns, or `1.0`
/// when no observation exists on that side yet.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pseudocosts {
    down: Vec<Record>,
    up: Vec<Record>,
    all_down: Record,
    all_up: Record,
}

impl Pseudocosts {
    // Below this a gain is treated as none, so a product score still ranks the other side.
    const FLOOR: f64 = 1e-6;

    /// Records an objective `gain` observed after moving `column` by `distance` in `direction`.
    ///
    /// Ignores non-positive or non-finite distances, non-finite gains, and overflowing per-unit
    /// gains.
    pub fn observe(
        &mut self,
        column: column::Id,
        direction: branch::Direction,
        distance: f64,
        gain: f64,
    ) {
        if !(distance > 0.0 && distance.is_finite() && gain.is_finite()) {
            return;
        }
        let per = gain.max(0.0) / distance;
        if !per.is_finite() {
            return;
        }
        let (records, all) = match direction {
            branch::Direction::Down => (&mut self.down, &mut self.all_down),
            branch::Direction::Up => (&mut self.up, &mut self.all_up),
        };
        if records.len() <= column.slot() {
            records.resize(column.slot() + 1, Record::default());
        }

        if let Some(record) = records.get_mut(column.slot()) {
            *record = record.observed(per);
            *all = all.observed(per);
        }
    }

    /// Updates pseudocosts from a solved child's LP `objective` relative to its parent `origin`.
    pub fn learn(&mut self, origin: node::Origin, objective: f64) {
        self.observe(
            origin.column(),
            origin.direction(),
            origin.distance(),
            objective - origin.objective(),
        );
    }

    /// Returns `true` when both down and up sides of `column` have at least `threshold`
    /// observations.
    pub fn reliable(&self, column: column::Id, threshold: settings::Observations) -> bool {
        [&self.down, &self.up].into_iter().all(|records| {
            records
                .get(column.slot())
                .is_some_and(|record| record.count() >= threshold)
        })
    }

    /// Estimates the objective increase for moving `column` by `distance` in `direction`.
    pub fn estimate(&self, column: column::Id, direction: branch::Direction, distance: f64) -> f64 {
        let (records, all) = match direction {
            branch::Direction::Down => (&self.down, self.all_down),
            branch::Direction::Up => (&self.up, self.all_up),
        };
        let per = records
            .get(column.slot())
            .and_then(Record::mean)
            .or_else(|| all.mean())
            .filter(|value| value.is_finite())
            .unwrap_or(1.0);

        per * distance
    }

    /// Estimates a node's expected LP objective by adding its branching pseudocost gain to its
    /// proven bound; returns `None` if the node has no known bound.
    pub fn expected(&self, node: &node::Node) -> Option<f64> {
        let bound = node.bound().known()?.approximate();
        let gain = node.origin().map_or(0.0, |origin| {
            self.estimate(origin.column(), origin.direction(), origin.distance())
        });

        Some(bound + gain)
    }

    /// Product branching score combining down and up gain estimates, floored at `1e-6` so a
    /// zero-gain side does not erase the other.
    pub fn score(down: f64, up: f64) -> f64 {
        down.max(Pseudocosts::FLOOR) * up.max(Pseudocosts::FLOOR)
    }
}

/// Running sum and observation count of per-unit objective gains on one side of a column.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Record {
    sum: f64,
    count: settings::Observations,
}

impl Record {
    /// Returns an updated record incorporating one per-unit `gain` observation, ignoring
    /// non-finite gains or sums that would overflow `f64`.
    pub fn observed(self, gain: f64) -> Record {
        if !gain.is_finite() {
            return self;
        }
        let sum = self.sum + gain;
        if !sum.is_finite() {
            return self;
        }
        Record {
            sum,
            count: self.count.next(),
        }
    }

    /// Number of observations accumulated in this record.
    pub fn count(&self) -> settings::Observations {
        self.count
    }

    /// Arithmetic mean of observed per-unit gains, or `None` when no observation has been recorded.
    pub fn mean(&self) -> Option<f64> {
        (self.count.get() > 0).then(|| self.sum / f64::from(self.count.get()))
    }
}

#[cfg(test)]
mod tests {
    use milp_core::lp::column as lp_column;
    use milp_core::testing::columns;
    use milp_simplex::column;

    use crate::branch::{self, pseudocost};
    use crate::tree::settings;

    fn column(slot: u32) -> lp_column::Id {
        lp_column::Id::new(
            columns::Columns::new(column::Bounds::new(0, 1).unwrap())
                .at(slot)
                .unwrap(),
        )
    }

    #[test]
    fn an_unobserved_column_borrows_the_mean_of_its_side() {
        let mut pseudocosts = pseudocost::Pseudocosts::default();
        assert_eq!(
            pseudocosts.estimate(column(3), branch::Direction::Up, 0.5),
            0.5
        );

        pseudocosts.observe(column(0), branch::Direction::Up, 0.5, 3.0);
        pseudocosts.observe(column(1), branch::Direction::Up, 1.0, 2.0);

        assert_eq!(
            pseudocosts.estimate(column(0), branch::Direction::Up, 1.0),
            6.0
        );
        assert_eq!(
            pseudocosts.estimate(column(3), branch::Direction::Up, 1.0),
            4.0
        );
        assert_eq!(
            pseudocosts.estimate(column(3), branch::Direction::Down, 2.0),
            2.0
        );
    }

    #[test]
    fn a_column_is_reliable_once_both_sides_have_enough_observations() {
        let mut pseudocosts = pseudocost::Pseudocosts::default();
        for _ in 0..2 {
            pseudocosts.observe(column(2), branch::Direction::Down, 1.0, 1.0);
        }
        assert!(!pseudocosts.reliable(column(2), settings::Observations::new(2)));

        for _ in 0..2 {
            pseudocosts.observe(column(2), branch::Direction::Up, 1.0, 1.0);
        }
        assert!(pseudocosts.reliable(column(2), settings::Observations::new(2)));
        assert!(!pseudocosts.reliable(column(2), settings::Observations::new(3)));
    }

    #[test]
    fn a_move_of_no_distance_teaches_nothing() {
        let mut pseudocosts = pseudocost::Pseudocosts::default();
        pseudocosts.observe(column(0), branch::Direction::Down, 0.0, 5.0);

        assert!(!pseudocosts.reliable(column(0), settings::Observations::new(1)));
    }

    #[test]
    fn the_score_keeps_a_side_without_gain_from_erasing_the_other() {
        assert!(
            pseudocost::Pseudocosts::score(0.0, 2.0) > pseudocost::Pseudocosts::score(0.0, 1.0)
        );
        assert_eq!(pseudocost::Pseudocosts::score(2.0, 3.0), 6.0);
    }

    #[test]
    fn overflowing_observations_do_not_poison_estimates() {
        let mut pseudocosts = pseudocost::Pseudocosts::default();
        pseudocosts.observe(column(0), branch::Direction::Down, 1e-308, 1e308);
        assert!(!pseudocosts.reliable(column(0), settings::Observations::new(1)));
        assert_eq!(
            pseudocosts.estimate(column(0), branch::Direction::Down, 0.0),
            0.0
        );

        pseudocosts.observe(column(1), branch::Direction::Up, 1.0, f64::MAX);
        pseudocosts.observe(column(1), branch::Direction::Up, 1.0, f64::MAX);
        let est = pseudocosts.estimate(column(1), branch::Direction::Up, 0.0);
        assert_eq!(est, 0.0);
        assert!(
            pseudocosts
                .estimate(column(1), branch::Direction::Up, 1.0)
                .is_finite()
        );
    }
}
