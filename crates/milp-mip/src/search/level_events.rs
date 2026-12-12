//! Parent-level progress events for objective levels solved as independent blocks.
//!
//! `levels` may split a level into decoupled component blocks after fixing columns out, and each
//! block search reports incumbents and dual bounds in its own block objective: a partial sum of
//! the parent objective that no parent incumbent can attain on its own. [`LevelEvents`] keeps the
//! best incumbent value and dual bound per block and forwards an incumbent only once every block
//! holds one, valued as the fixed-column offset plus the block sum, so each announced objective is
//! one the parent outcome can justify. Repeats that do not strictly improve the announced value
//! (a carried incumbent re-verified by a later slice) are dropped, and epoch dual bounds are
//! forwarded combined the same way, or as unknown while any block still lacks one. Node counts and
//! tree progress stay block-local. Work stamps never decrease across forwarded events. Each event
//! costs `O(blocks)` exact additions; no search decision reads this state.

use milp_core::problem;
use milp_exact::number;

use crate::heur;
use crate::search;

/// Per-level combination state for block-local incumbents and dual bounds.
pub(crate) struct LevelEvents {
    level: problem::objective::LevelId,
    offset: number::Rational,
    incumbents: Vec<Option<number::Rational>>,
    bounds: Vec<Option<number::Rational>>,
    announced: Option<number::Rational>,
    last_sub_ticks: u64,
}

impl LevelEvents {
    /// Starts a level with `blocks` block searches and the objective `offset` of fixed columns.
    pub(crate) fn new(level: problem::objective::LevelId, offset: i128, blocks: usize) -> Self {
        Self {
            level,
            offset: number::Rational::from(offset),
            incumbents: vec![None; blocks],
            bounds: vec![None; blocks],
            announced: None,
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

    /// Folds a block slice's final dual bound in; root-settled blocks commit no epochs.
    pub(crate) fn record_bound(&mut self, block: usize, bound: Option<&number::Rational>) {
        if let Some(b) = bound {
            raise(self.bounds.get_mut(block), b);
        }
    }

    /// Announces the incumbent of a level whose columns were all fixed before any block split.
    pub(crate) fn settle_fixed(
        &mut self,
        observer: &mut dyn search::SearchObserver,
        cumulative_sub_ticks: u64,
    ) {
        if self.incumbents.is_empty() {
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

    fn announce(
        &mut self,
        observer: &mut dyn search::SearchObserver,
        source: heur::CandidateSource,
        cumulative_sub_ticks: u64,
    ) {
        let Some(total) = combine(&self.offset, &self.incumbents) else {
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
                if lower(self.level.incumbents.get_mut(self.block), objective) {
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
            } => {
                if let Some(b) = best_dual_bound {
                    raise(self.level.bounds.get_mut(self.block), b);
                }
                let stamp = self.level.stamp(*cumulative_sub_ticks);
                self.observer
                    .on_event(&search::SearchEvent::EpochCommitted {
                        epoch: *epoch,
                        nodes_explored: *nodes_explored,
                        best_dual_bound: combine(&self.level.offset, &self.level.bounds),
                        cumulative_sub_ticks: stamp,
                        tree_progress: *tree_progress,
                    });
            }
            other => self.observer.on_event(other),
        }
    }
}

/// Lowers `slot` to `value`; returns whether it strictly improved.
fn lower(slot: Option<&mut Option<number::Rational>>, value: &number::Rational) -> bool {
    match slot {
        Some(s) if s.as_ref().is_none_or(|old| value < old) => {
            *s = Some(value.clone());
            true
        }
        _ => false,
    }
}

fn raise(slot: Option<&mut Option<number::Rational>>, value: &number::Rational) {
    if let Some(s) = slot
        && s.as_ref().is_none_or(|old| value > old)
    {
        *s = Some(value.clone());
    }
}

/// Offset plus every block value, or `None` while any block lacks one.
fn combine(
    offset: &number::Rational,
    vals: &[Option<number::Rational>],
) -> Option<number::Rational> {
    vals.iter()
        .try_fold(offset.clone(), |acc, v| v.as_ref().map(|v| acc + v))
}

#[cfg(test)]
mod tests {
    use milp_core::problem;
    use milp_exact::number;

    use crate::heur;
    use crate::kernel::estimate;
    use crate::search;
    use crate::search::level_events;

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
        lvl.record_bound(0, Some(&q(2)));
        search::SearchObserver::on_event(&mut lvl.scope(&mut rec, 1), &epoch(6, 20));
        search::SearchObserver::on_event(&mut lvl.scope(&mut rec, 1), &epoch(4, 30));
        assert_eq!(bounds(&rec), vec![None, Some(q(5)), Some(q(5))]);
    }

    #[test]
    fn fully_fixed_level_announces_its_offset_once() {
        let mut rec = Recorder::default();
        let mut lvl = level_events::LevelEvents::new(level(), 12, 0);
        lvl.settle_fixed(&mut rec, 9);
        lvl.settle_fixed(&mut rec, 11);
        assert_eq!(incumbents(&rec), vec![(q(12), 9)]);

        let mut with_block = level_events::LevelEvents::new(level(), 12, 1);
        with_block.settle_fixed(&mut rec, 13);
        assert_eq!(incumbents(&rec).len(), 1);
    }
}
