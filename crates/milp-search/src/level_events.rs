//! Parent-level progress events for objective levels solved as independent blocks.
//!
//! `levels` may split a level into decoupled component blocks after fixing columns out, and each
//! block search reports incumbents and dual bounds in its own block objective: a partial sum of
//! the parent objective that no parent incumbent can attain on its own. [`LevelEvents`] keeps the
//! best incumbent value and dual bound per block and forwards an incumbent only once every block
//! holds one, valued as the fixed-column offset plus the block sum, so each announced objective is
//! one the parent outcome can justify. Repeats that do not strictly improve the announced value
//! (a carried incumbent re-verified by a later slice) are dropped. Root and epoch dual bounds are
//! combined the same way; a root bound is withheld and an epoch bound reported as unknown while
//! any block still lacks one. Node counts and tree progress stay block-local. Work stamps never
//! decrease across forwarded events. Per-block values are kept with running sums, so each event
//! costs `O(1)` exact additions; no search decision reads this state.

use milp_core::{clock, problem};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::metrics;

use crate as search;
use crate::branch::close_reason;

/// Per-level combination state for block-local incumbents and dual bounds.
pub(crate) struct LevelEvents {
    level: problem::objective::LevelId,
    offset: number::Rational,
    incumbents: BlockSums,
    bounds: BlockSums,
    announced: Option<number::Rational>,
    announced_bound: Option<number::Rational>,
    last_sub_ticks: u64,
}

impl LevelEvents {
    /// Starts a level with `blocks` block searches and the objective `offset` of fixed columns.
    pub(crate) fn new(level: problem::objective::LevelId, offset: i128, blocks: usize) -> Self {
        Self {
            level,
            offset: number::Rational::from(offset),
            incumbents: BlockSums::new(blocks),
            bounds: BlockSums::new(blocks),
            announced: None,
            announced_bound: None,
            last_sub_ticks: 0,
        }
    }

    /// Observer for one block search of this level, forwarding to `observer` in parent space.
    pub(crate) fn scope<'s>(
        &'s mut self,
        observer: &'s mut dyn search::SearchObserver,
        block: usize,
    ) -> BlockEvents<'s> {
        BlockEvents {
            level: self,
            observer,
            block,
        }
    }

    /// Folds a block slice's final dual bound in without emitting a `DualBoundImproved` event
    /// (used when a slice stops at an outer work limit so `L` vs `2*L` prefix determinism holds).
    pub(crate) fn record_bound_quiet(&mut self, block: usize, bound: Option<&number::Rational>) {
        if let Some(b) = bound {
            let _ = self.bounds.raise(block, b);
        }
    }

    /// Folds a block slice's final dual bound in and announces the level dual bound when the
    /// last missing block settles or the level bound improves.
    pub(crate) fn record_bound(
        &mut self,
        block: usize,
        bound: Option<&number::Rational>,
        observer: &mut dyn search::SearchObserver,
        cumulative_sub_ticks: u64,
    ) {
        if let Some(b) = bound
            && self.bounds.raise(block, b)
        {
            self.announce_bound(observer, cumulative_sub_ticks);
        }
    }

    /// Announces the incumbent and dual bound of a level whose columns were all fixed before any
    /// block split.
    pub(crate) fn settle_fixed(
        &mut self,
        observer: &mut dyn search::SearchObserver,
        cumulative_sub_ticks: u64,
    ) {
        if self.incumbents.blocks() == 0 {
            self.announce_bound(observer, cumulative_sub_ticks);
            self.announce(
                observer,
                heur::CandidateSource::PreLpTrivial,
                cumulative_sub_ticks,
            );
        }
    }

    fn stamp(&mut self, cumulative_sub_ticks: u64) -> u64 {
        self.last_sub_ticks = self.last_sub_ticks.max(cumulative_sub_ticks);
        self.last_sub_ticks
    }

    fn announce_bound(
        &mut self,
        observer: &mut dyn search::SearchObserver,
        cumulative_sub_ticks: u64,
    ) {
        let Some(total) = self.bounds.total(&self.offset) else {
            return;
        };
        let capped = match self.announced.as_ref() {
            Some(inc) if inc < &total => inc.clone(),
            _ => total,
        };
        if self.announced_bound.as_ref().is_some_and(|a| capped <= *a) {
            return;
        }
        self.announced_bound = Some(capped.clone());
        let stamp = self.stamp(cumulative_sub_ticks);
        observer.on_event(&search::SearchEvent::DualBoundImproved {
            level: self.level,
            bound: capped,
            cumulative_sub_ticks: stamp,
        });
    }

    fn announce(
        &mut self,
        observer: &mut dyn search::SearchObserver,
        source: heur::CandidateSource,
        cumulative_sub_ticks: u64,
    ) {
        let Some(total) = self.incumbents.total(&self.offset) else {
            return;
        };
        if self.announced.as_ref().is_some_and(|a| total >= *a) {
            return;
        }
        self.announced = Some(total.clone());
        let stamp = self.stamp(cumulative_sub_ticks);
        observer.on_event(&search::SearchEvent::IncumbentAccepted {
            level: self.level,
            objective: total,
            source,
            cumulative_sub_ticks: stamp,
        });
    }
}

/// [`search::SearchObserver`] translating one block's events into its level's parent space.
pub(crate) struct BlockEvents<'s> {
    level: &'s mut LevelEvents,
    observer: &'s mut dyn search::SearchObserver,
    block: usize,
}

impl search::SearchObserver for BlockEvents<'_> {
    fn on_event(&mut self, event: &search::SearchEvent) {
        match event {
            search::SearchEvent::IncumbentAccepted {
                objective,
                source,
                cumulative_sub_ticks,
                ..
            } => {
                if self.level.incumbents.lower(self.block, objective) {
                    self.level
                        .announce(self.observer, *source, *cumulative_sub_ticks);
                }
            }
            search::SearchEvent::EpochCommitted {
                epoch,
                nodes_explored,
                best_dual_bound,
                cumulative_sub_ticks,
                tree_progress,
                ..
            } => {
                if let Some(b) = best_dual_bound {
                    let _ = self.level.bounds.raise(self.block, b);
                }
                let stamp = self.level.stamp(*cumulative_sub_ticks);
                self.observer
                    .on_event(&search::SearchEvent::EpochCommitted {
                        level: self.level.level,
                        epoch: *epoch,
                        nodes_explored: *nodes_explored,
                        best_dual_bound: self.level.bounds.total(&self.level.offset),
                        cumulative_sub_ticks: stamp,
                        tree_progress: *tree_progress,
                    });
            }
            search::SearchEvent::DualBoundImproved {
                bound,
                cumulative_sub_ticks,
                ..
            } => {
                if self.level.bounds.raise(self.block, bound) {
                    self.level
                        .announce_bound(self.observer, *cumulative_sub_ticks);
                }
            }
            other => self.observer.on_event(other),
        }
    }
}

/// Best value per block with their running sum and the count of blocks still without one, so the
/// level total costs `O(1)`.
struct BlockSums {
    values: Vec<Option<number::Rational>>,
    sum: number::Rational,
    missing: usize,
}

impl BlockSums {
    fn new(blocks: usize) -> Self {
        Self {
            values: vec![None; blocks],
            sum: number::Rational::zero(),
            missing: blocks,
        }
    }

    fn blocks(&self) -> usize {
        self.values.len()
    }

    /// Lowers `block` to `value`; returns whether it strictly improved.
    fn lower(&mut self, block: usize, value: &number::Rational) -> bool {
        self.replace_if(block, value, |old| value < old)
    }

    /// Raises `block` to `value`; returns whether it strictly improved.
    fn raise(&mut self, block: usize, value: &number::Rational) -> bool {
        self.replace_if(block, value, |old| value > old)
    }

    fn replace_if(
        &mut self,
        block: usize,
        value: &number::Rational,
        better: impl Fn(&number::Rational) -> bool,
    ) -> bool {
        let Some(slot) = self.values.get_mut(block) else {
            return false;
        };
        match slot.take() {
            Some(old) if !better(&old) => {
                *slot = Some(old);
                return false;
            }
            Some(old) => self.sum = self.sum.clone() - &old,
            None => self.missing = self.missing.saturating_sub(1),
        }
        self.sum = self.sum.clone() + value;
        *slot = Some(value.clone());

        true
    }

    /// `offset` plus every block value, or `None` while any block lacks one.
    fn total(&self, offset: &number::Rational) -> Option<number::Rational> {
        (self.missing == 0).then(|| offset.clone() + &self.sum)
    }
}

pub(super) fn cancelled_early_outcome(
    first_id: problem::objective::LevelId,
) -> search::SolveOutcome {
    let reason = clock::StopReason::Cancelled;
    search::SolveOutcome {
        status: search::SolveStatus::UnsettledStopped { reason },
        incumbent: None,
        levels: vec![search::LevelOutcome {
            level: first_id,
            status: search::SolveStatus::UnsettledStopped { reason },
            best_dual_bound: None,
            best_incumbent: None,
            hold_state: search::HoldState::None,
            nodes_explored: 0,
            work_spent_sub_ticks: 0,
            incumbent_trail: search::IncumbentTrail::default(),
        }],
        metrics: metrics::Metrics::new(),
        closes: close_reason::CloseCounts::default(),
        heuristics: heur::scheduler::HeurScheduler::default(),
        witnesses: search::SolveWitnesses {
            optimality: None,
            infeasibility_ray: None,
            vipr_status: crate::ViprStatus::NotRequested,
            #[cfg(feature = "vipr")]
            vipr_proof: None,
            #[cfg(feature = "vipr")]
            level_vipr_proofs: Vec::new(),
        },
    }
}

pub(super) fn infeasible_outcome(
    first_id: problem::objective::LevelId,
    nodes_explored: u64,
    work_spent_sub_ticks: u64,
) -> search::SolveOutcome {
    search::SolveOutcome {
        status: search::SolveStatus::Infeasible,
        incumbent: None,
        levels: vec![search::LevelOutcome {
            level: first_id,
            status: search::SolveStatus::Infeasible,
            best_dual_bound: None,
            best_incumbent: None,
            hold_state: search::HoldState::None,
            nodes_explored,
            work_spent_sub_ticks,
            incumbent_trail: search::IncumbentTrail::default(),
        }],
        metrics: metrics::Metrics::new(),
        closes: close_reason::CloseCounts::default(),
        heuristics: heur::scheduler::HeurScheduler::default(),
        witnesses: search::SolveWitnesses {
            optimality: None,
            infeasibility_ray: None,
            vipr_status: crate::ViprStatus::NotRequested,
            #[cfg(feature = "vipr")]
            vipr_proof: None,
            #[cfg(feature = "vipr")]
            level_vipr_proofs: Vec::new(),
        },
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem;
    use milp_exact::number;
    use milp_heur as heur;
    use milp_model::kernel::estimate;

    use crate as search;
    use crate::level_events;

    #[derive(Default)]
    struct Recorder {
        events: Vec<search::SearchEvent>,
    }

    impl search::SearchObserver for Recorder {
        fn on_event(&mut self, event: &search::SearchEvent) {
            self.events.push(event.clone());
        }
    }

    fn level() -> problem::objective::LevelId {
        problem::objective::LevelId::new(0)
    }

    fn inc(value: i64, ticks: u64) -> search::SearchEvent {
        search::SearchEvent::IncumbentAccepted {
            level: level(),
            objective: number::Rational::from(value),
            source: heur::CandidateSource::Rounding,
            cumulative_sub_ticks: ticks,
        }
    }

    fn epoch(bound: i64, ticks: u64) -> search::SearchEvent {
        search::SearchEvent::EpochCommitted {
            level: level(),
            epoch: 0,
            nodes_explored: 1,
            best_dual_bound: Some(number::Rational::from(bound)),
            cumulative_sub_ticks: ticks,
            tree_progress: estimate::TreeProgress::default(),
        }
    }

    fn incumbents(rec: &Recorder) -> Vec<(number::Rational, u64)> {
        rec.events
            .iter()
            .filter_map(|e| match e {
                search::SearchEvent::IncumbentAccepted {
                    objective,
                    cumulative_sub_ticks,
                    ..
                } => Some((objective.clone(), *cumulative_sub_ticks)),
                _ => None,
            })
            .collect()
    }

    fn bounds(rec: &Recorder) -> Vec<Option<number::Rational>> {
        rec.events
            .iter()
            .filter_map(|e| match e {
                search::SearchEvent::EpochCommitted {
                    best_dual_bound, ..
                } => Some(best_dual_bound.clone()),
                _ => None,
            })
            .collect()
    }

    fn q(v: i64) -> number::Rational {
        number::Rational::from(v)
    }

    #[test]
    fn block_incumbents_wait_for_every_block_across_a_block_ladder() {
        for blocks in 1..=4_usize {
            let mut rec = Recorder::default();
            let mut lvl = level_events::LevelEvents::new(level(), 7, blocks);
            for b in 0..blocks {
                let mut scope = lvl.scope(&mut rec, b);
                search::SearchObserver::on_event(&mut scope, &inc(10, 100));
                search::SearchObserver::on_event(&mut scope, &inc(10, 110));
            }
            let sum = 7 + 10 * i64::try_from(blocks).unwrap_or(0);
            assert_eq!(incumbents(&rec), vec![(q(sum), 100)], "blocks={blocks}");

            let mut scope = lvl.scope(&mut rec, blocks - 1);
            search::SearchObserver::on_event(&mut scope, &inc(4, 50));
            assert_eq!(
                incumbents(&rec).last(),
                Some(&(q(sum - 6), 100)),
                "stamps never decrease, blocks={blocks}"
            );
        }
    }

    #[test]
    fn epoch_bounds_combine_once_every_block_has_one() {
        let mut rec = Recorder::default();
        let mut lvl = level_events::LevelEvents::new(level(), -3, 2);
        search::SearchObserver::on_event(&mut lvl.scope(&mut rec, 1), &epoch(5, 10));
        lvl.record_bound(0, Some(&q(2)), &mut rec, 15);
        search::SearchObserver::on_event(&mut lvl.scope(&mut rec, 1), &epoch(6, 20));
        search::SearchObserver::on_event(&mut lvl.scope(&mut rec, 1), &epoch(4, 30));
        assert_eq!(bounds(&rec), vec![None, Some(q(5)), Some(q(5))]);
        assert_eq!(root_bounds(&rec), vec![(q(4), 15)]);
    }

    #[test]
    fn fully_fixed_level_announces_its_offset_once() {
        let mut rec = Recorder::default();
        let mut lvl = level_events::LevelEvents::new(level(), 12, 0);
        lvl.settle_fixed(&mut rec, 9);
        lvl.settle_fixed(&mut rec, 11);
        assert_eq!(incumbents(&rec), vec![(q(12), 9)]);
        assert_eq!(root_bounds(&rec), vec![(q(12), 9)]);

        let mut with_block = level_events::LevelEvents::new(level(), 12, 1);
        with_block.settle_fixed(&mut rec, 13);
        assert_eq!(incumbents(&rec).len(), 1);
        assert_eq!(root_bounds(&rec).len(), 1);
    }

    fn root_bound(bound: i64, ticks: u64) -> search::SearchEvent {
        search::SearchEvent::DualBoundImproved {
            level: level(),
            bound: number::Rational::from(bound),
            cumulative_sub_ticks: ticks,
        }
    }

    fn root_bounds(rec: &Recorder) -> Vec<(number::Rational, u64)> {
        rec.events
            .iter()
            .filter_map(|e| match e {
                search::SearchEvent::DualBoundImproved {
                    bound,
                    cumulative_sub_ticks,
                    ..
                } => Some((bound.clone(), *cumulative_sub_ticks)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn root_bounds_lift_by_the_rest_of_the_level_across_a_block_ladder() {
        for blocks in [1_usize, 2, 3, 8] {
            let mut rec = Recorder::default();
            let mut lvl = level_events::LevelEvents::new(level(), 4, blocks);
            // Each block reports a root bound and a stalled repeat; only a complete level reports.
            for b in 0..blocks {
                let mut scope = lvl.scope(&mut rec, b);
                search::SearchObserver::on_event(&mut scope, &root_bound(3, 20));
                search::SearchObserver::on_event(&mut scope, &root_bound(3, 30));
            }
            let n = i64::try_from(blocks).unwrap_or(0);
            assert_eq!(
                root_bounds(&rec),
                vec![(q(4 + 3 * n), 20)],
                "blocks={blocks}"
            );

            // A later cut round on the first block tightens the level total; stamps never drop.
            let mut scope = lvl.scope(&mut rec, 0);
            search::SearchObserver::on_event(&mut scope, &root_bound(10, 5));
            assert_eq!(
                root_bounds(&rec).last(),
                Some(&(q(4 + 3 * n + 7), 20)),
                "blocks={blocks}"
            );
        }
    }

    #[test]
    fn block_sums_stay_exact_through_replacements_across_block_counts() {
        for blocks in [1_usize, 2, 3, 8] {
            let mut sums = level_events::BlockSums::new(blocks);
            let offset = q(4);
            let mut expected = 4;
            for b in 0..blocks {
                assert_eq!(sums.total(&offset), None, "blocks={blocks}");
                let v = i64::try_from(b).unwrap_or(0) * 10 + 1;
                assert!(sums.lower(b, &q(v)));
                expected += v;
            }
            assert_eq!(sums.total(&offset), Some(q(expected)), "blocks={blocks}");
            // A worse value is refused; a better one replaces the old one in the sum.
            assert!(!sums.lower(0, &q(2)));
            assert!(sums.lower(0, &q(-5)));
            assert_eq!(
                sums.total(&offset),
                Some(q(expected - 6)),
                "blocks={blocks}"
            );
            assert!(sums.raise(blocks - 1, &q(1000)));
            assert!(!sums.raise(blocks - 1, &q(999)));
        }
    }
}
