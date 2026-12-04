//! Cross-level pseudocost, conflict, inference, and closure tables for hybrid reliability
//! branching.
//!
//! # References
//!
//! - M. Bénichou, J. M. Gauthier, P. Girodet, G. Hentges, G. Ribière, O. Vincent (1971). Experiments in mixed-integer linear programming. Mathematical Programming 1(1):76-94.
//! - J. T. Linderoth, M. W. P. Savelsbergh (1999). A computational study of search strategies for mixed integer programming. INFORMS Journal on Computing 11(2):173-187.
//! - Tobias Achterberg, Thorsten Koch, Alexander Martin (2005). Branching rules revisited. Operations Research Letters 33(1):42-54.
//! - Tobias Achterberg (2007). Conflict analysis in mixed integer programming. Discrete Optimization 4(1):4-20.

use milp_core::lp::{column, formulation};

use crate::tree::settings;
use crate::{branch, node};

/// Per-column pseudocost, conflict, inference, and closure estimates carried across levels.
///
/// Unobserved columns fall back to the aggregate side mean across all observed columns, or `1.0`
/// when no observation exists on that side yet. Conflict scores use deterministic geometric bumps
/// rescaled at `1e100`, while post-reliability gains transition to an exponential moving average.
#[derive(Clone, Debug, PartialEq)]
pub struct Pseudocosts {
    down: Vec<Record>,
    up: Vec<Record>,
    all_down: Record,
    all_up: Record,
    conflict_score: Vec<f64>,
    conflict_bump: f64,
    conflict_max: f64,
    inference_score: Vec<f64>,
    inference_max: f64,
    closure_hits: Vec<u32>,
    degree_hints: Vec<f64>,
    updates_since_restart: u64,
}

impl Default for Pseudocosts {
    fn default() -> Pseudocosts {
        Pseudocosts {
            down: Vec::new(),
            up: Vec::new(),
            all_down: Record::default(),
            all_up: Record::default(),
            conflict_score: Vec::new(),
            conflict_bump: 1.0,
            conflict_max: 0.0,
            inference_score: Vec::new(),
            inference_max: 0.0,
            closure_hits: Vec::new(),
            degree_hints: Vec::new(),
            updates_since_restart: 0,
        }
    }
}

impl Pseudocosts {
    // Below this a gain is treated as none, so a product score still ranks the other side.
    const FLOOR: f64 = 1e-6;
    const CONFLICT_GROWTH: f64 = 1.05;
    const RESCALE_LIMIT: f64 = 1e100;
    const RESCALE_FACTOR: f64 = 1e-100;

    /// Returns `true` when structural row-degree hints have been initialized.
    pub fn has_structure(&self) -> bool {
        !self.degree_hints.is_empty()
    }

    /// Initializes structural row-degree tie-break hints from `formulation` once per search.
    pub fn init_structure(&mut self, formulation: &formulation::Formulation) {
        let count = formulation.map().count();
        if count == 0 {
            return;
        }
        let max_deg = formulation
            .map()
            .columns()
            .filter(|&(_, kind)| kind == milp_core::model::column::Integrality::Integer)
            .map(|(col, _)| formulation.incident_rows(col).len())
            .max()
            .unwrap_or(1)
            .max(1);
        let max_deg_f = f64::from(u32::try_from(max_deg).unwrap_or(u32::MAX));
        self.degree_hints.resize(count, 0.0);
        for (col, kind) in formulation.map().columns() {
            if kind != milp_core::model::column::Integrality::Integer {
                continue;
            }
            if let Some(slot) = self.degree_hints.get_mut(col.slot()) {
                let deg = u32::try_from(formulation.incident_rows(col).len()).unwrap_or(u32::MAX);
                *slot = (f64::from(deg) / max_deg_f).clamp(0.0, 1.0);
            }
        }
    }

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

    /// Bumps the deterministic conflict activity for `column` by `weight` and triggers
    /// `1e-100` rescaling whenever scores reach `1e100`.
    pub fn bump_conflict(&mut self, column: column::Id, weight: f64) {
        if !(weight > 0.0 && weight.is_finite()) {
            return;
        }
        let slot = column.slot();
        if self.conflict_score.len() <= slot {
            self.conflict_score.resize(slot + 1, 0.0);
        }
        let delta = self.conflict_bump * weight;
        if !delta.is_finite() {
            self.rescale_conflicts();
        }
        let next =
            self.conflict_score.get(slot).copied().unwrap_or(0.0) + self.conflict_bump * weight;
        if !next.is_finite() || next >= Pseudocosts::RESCALE_LIMIT {
            self.rescale_conflicts();
            if let Some(entry) = self.conflict_score.get_mut(slot) {
                *entry += self.conflict_bump * weight;
                if *entry > self.conflict_max {
                    self.conflict_max = *entry;
                }
            }
        } else if let Some(entry) = self.conflict_score.get_mut(slot) {
            *entry = next;
            if next > self.conflict_max {
                self.conflict_max = next;
            }
        }
        self.updates_since_restart = self.updates_since_restart.saturating_add(1);
    }

    /// Advances conflict bump factor by `1.05x` after a conflict event, rescaling at `1e100`.
    pub fn step_conflict_decay(&mut self) {
        let next = self.conflict_bump * Pseudocosts::CONFLICT_GROWTH;
        if !next.is_finite() || next >= Pseudocosts::RESCALE_LIMIT {
            self.rescale_conflicts();
        } else {
            self.conflict_bump = next;
        }
    }

    /// Increments the closed-probe closure count for `column`.
    pub fn record_closure(&mut self, column: column::Id) {
        let slot = column.slot();
        if self.closure_hits.len() <= slot {
            self.closure_hits.resize(slot + 1, 0);
        }
        if let Some(hit) = self.closure_hits.get_mut(slot) {
            *hit = hit.saturating_add(1);
        }
        self.updates_since_restart = self.updates_since_restart.saturating_add(1);
    }

    /// Accumulates bounded domain-inference strength observed after branching/tightening `column`.
    pub fn record_inference(&mut self, column: column::Id, count: f64) {
        if !(count > 0.0 && count.is_finite()) {
            return;
        }
        let slot = column.slot();
        if self.inference_score.len() <= slot {
            self.inference_score.resize(slot + 1, 0.0);
        }
        let next = self.inference_score.get(slot).copied().unwrap_or(0.0) + count;
        if !next.is_finite() || next >= Pseudocosts::RESCALE_LIMIT {
            for entry in &mut self.inference_score {
                *entry *= Pseudocosts::RESCALE_FACTOR;
            }
            self.inference_max *= Pseudocosts::RESCALE_FACTOR;
            if let Some(entry) = self.inference_score.get_mut(slot) {
                *entry += count * Pseudocosts::RESCALE_FACTOR;
                if *entry > self.inference_max {
                    self.inference_max = *entry;
                }
            }
        } else if let Some(entry) = self.inference_score.get_mut(slot) {
            *entry = next;
            if next > self.inference_max {
                self.inference_max = next;
            }
        }
    }

    /// Conflict/closure updates recorded since the previous tree restart check.
    pub fn updates_since_restart(&self) -> u64 {
        self.updates_since_restart
    }

    /// Resets the restart-activity counter after a root restart.
    pub fn clear_restart_updates(&mut self) {
        self.updates_since_restart = 0;
    }

    /// Normalized conflict score in `[0.0, 1.0]` for `column`.
    pub fn conflict_norm(&self, column: column::Id) -> f64 {
        if self.conflict_max <= 0.0 || !self.conflict_max.is_finite() {
            return 0.0;
        }
        let raw = self
            .conflict_score
            .get(column.slot())
            .copied()
            .unwrap_or(0.0);
        (raw / self.conflict_max).clamp(0.0, 1.0)
    }

    /// Normalized inference score in `[0.0, 1.0]` for `column`.
    pub fn inference_norm(&self, column: column::Id) -> f64 {
        if self.inference_max <= 0.0 || !self.inference_max.is_finite() {
            return 0.0;
        }
        let raw = self
            .inference_score
            .get(column.slot())
            .copied()
            .unwrap_or(0.0);
        (raw / self.inference_max).clamp(0.0, 1.0)
    }

    /// Recorded closed-probe count on `column`.
    pub fn closure_hits(&self, column: column::Id) -> u32 {
        self.closure_hits.get(column.slot()).copied().unwrap_or(0)
    }

    /// Normalized structural row degree in `[0.0, 1.0]` for `column`.
    pub fn degree_hint(&self, column: column::Id) -> f64 {
        self.degree_hints.get(column.slot()).copied().unwrap_or(0.0)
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

    /// Hybrid branching score combining pseudocost product with conflict activity, closed-probe
    /// frequency, inference signal, balanced fractionality, and structural row degree.
    pub fn hybrid_score(
        &self,
        column: column::Id,
        down: f64,
        up: f64,
        dist_down: f64,
        dist_up: f64,
    ) -> f64 {
        let base = Pseudocosts::score(down, up);
        let frac = dist_down.min(dist_up).clamp(Pseudocosts::FLOOR, 0.5);
        let conflict = self.conflict_norm(column);
        let closure = f64::from(self.closure_hits(column));
        let closure_bonus = closure / (1.0 + closure);
        let inference = self.inference_norm(column);
        let degree = self.degree_hint(column);
        let factor = 1.0 + 0.02 * conflict + 0.01 * closure_bonus;
        let aux =
            1e-3 * conflict + 2e-4 * closure_bonus + 1e-4 * inference + 1e-5 * frac + 1e-6 * degree;
        base * factor + aux
    }

    fn rescale_conflicts(&mut self) {
        for entry in &mut self.conflict_score {
            *entry *= Pseudocosts::RESCALE_FACTOR;
        }
        self.conflict_bump *= Pseudocosts::RESCALE_FACTOR;
        if self.conflict_bump <= 0.0 || !self.conflict_bump.is_finite() {
            self.conflict_bump = 1.0;
        }
        self.conflict_max *= Pseudocosts::RESCALE_FACTOR;
    }
}

/// Running sum, EMA, and observation count of per-unit objective gains on one side of a column.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Record {
    sum: f64,
    ema: f64,
    count: settings::Observations,
}

impl Record {
    const EMA_ALPHA: f64 = 0.25;
    const EMA_THRESHOLD: u32 = 8;

    /// Returns an updated record incorporating one per-unit `gain` observation, ignoring
    /// non-finite gains or sums that would overflow `f64`.
    pub fn observed(self, gain: f64) -> Record {
        if !gain.is_finite() {
            return self;
        }
        let next_count = self.count.next();
        if self.count.get() < Record::EMA_THRESHOLD {
            let sum = self.sum + gain;
            if !sum.is_finite() {
                return self;
            }
            let ema = sum / f64::from(next_count.get());
            Record {
                sum,
                ema,
                count: next_count,
            }
        } else {
            let ema = Record::EMA_ALPHA * gain + (1.0 - Record::EMA_ALPHA) * self.ema;
            if !ema.is_finite() {
                return self;
            }
            Record {
                sum: self.sum,
                ema,
                count: next_count,
            }
        }
    }

    /// Number of observations accumulated in this record.
    pub fn count(&self) -> settings::Observations {
        self.count
    }

    /// Effective per-unit gain estimate, switching from arithmetic mean to EMA (`alpha = 0.25`)
    /// once eight observations accumulate.
    pub fn mean(&self) -> Option<f64> {
        (self.count.get() > 0).then(|| {
            if self.count.get() >= Record::EMA_THRESHOLD {
                self.ema
            } else {
                self.sum / f64::from(self.count.get())
            }
        })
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
