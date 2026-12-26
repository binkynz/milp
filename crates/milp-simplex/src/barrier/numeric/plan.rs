//! Division of the elimination tree into runs of panels that can be factored side by side.
//!
//! # References
//!
//! - Alan George, Joseph W. H. Liu, Esmond Ng (1989). Communication results for parallel sparse Cholesky factorization on a hypercube. Parallel Computing 10(3):287-298.
//! - Al Geist, Esmond Ng (1989). Task scheduling for parallel sparse Cholesky factorization. International Journal of Parallel Programming 18(4):291-314.

use std::ops::Range;

use milp_core::exec;

use crate::barrier::{kernel, symbolic};
use crate::session;

const SITE: &&str = &"barrier::numeric::plan";

// Steps the panels could have taken in the time an epoch takes to begin and end.
const EPOCH: u64 = 1_000_000;

// How often the runs are halved below one worker's part of the work, to let them even out.
const FINER: u32 = 4;

/// Runs of panels that each hold every panel below their own, in ascending order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Plan {
    pub(super) runs: Vec<Range<usize>>,
    /// The runs from the most work to the least.
    pub(super) order: Vec<usize>,
    // Steps of the epoch, of its busiest worker and of the panels outside of the runs, one after
    // the other.
    span: u64,
}

impl Plan {
    /// The division expected to end first with `workers` workers, or `None` if no division beats
    /// going through the panels in turn.
    pub(super) fn new(
        symbolic: &symbolic::Symbolic,
        workers: exec::WorkerCount,
    ) -> Result<Option<Plan>, session::InvariantError> {
        let tree = Tree::new(symbolic)?;
        let halvings = u32::from(workers.get()).ilog2() + FINER;
        let mut best: Option<Plan> = None;
        for halved in 1..=halvings {
            let plan = tree.cut(tree.total >> halved, workers)?;
            if plan.span < best.as_ref().map_or(tree.total, |best| best.span) {
                best = Some(plan);
            }
        }
        Ok(best)
    }
}

// The elimination tree from the roots down.
pub(super) struct Tree<'s> {
    work: &'s [u64],
    // First panel of every subtree.
    first: Vec<usize>,
    total: u64,
}

impl<'s> Tree<'s> {
    pub(super) fn new(
        symbolic: &'s symbolic::Symbolic,
    ) -> Result<Tree<'s>, session::InvariantError> {
        let work = symbolic.work();
        let mut first: Vec<usize> = (0..work.len()).collect();
        let mut total = 0_u64;
        for (panel, work) in work.iter().enumerate() {
            let begin = kernel::at(&first, panel, SITE)?;
            match symbolic.parent(panel)? {
                Some(parent) => {
                    let first = kernel::at_mut(&mut first, parent, SITE)?;
                    *first = begin.min(*first);
                }
                None => total = total.saturating_add(*work),
            }
        }

        Ok(Tree { work, first, total })
    }

    /// Takes subtrees of at most `grain` steps, next to each other as long as they stay within it.
    /// Going down from the last panel meets every subtree at its root.
    pub(super) fn cut(
        &self,
        grain: u64,
        workers: exec::WorkerCount,
    ) -> Result<Plan, session::InvariantError> {
        let mut runs: Vec<(Range<usize>, u64)> = Vec::new();
        let mut end = self.work.len();
        while let Some(panel) = end.checked_sub(1) {
            let work = kernel::at(self.work, panel, SITE)?;
            if work > grain {
                end = panel;
                continue;
            }
            let begin = kernel::at(&self.first, panel, SITE)?;
            match runs.last_mut() {
                Some((run, held)) if run.start == end && held.saturating_add(work) <= grain => {
                    run.start = begin;
                    *held = held.saturating_add(work);
                }
                _ => runs.push((begin..end, work)),
            }
            end = begin;
        }
        runs.reverse();

        let mut order: Vec<usize> = (0..runs.len()).collect();
        let held = |&run: &usize| runs.get(run).map_or(0, |run| run.1);
        order.sort_by_key(|run| std::cmp::Reverse(held(run)));
        let mut busy = vec![0_u64; workers.as_usize()];
        for work in order.iter().map(held) {
            if let Some(least) = busy.iter_mut().min() {
                *least = least.saturating_add(work);
            }
        }
        let inside = runs
            .iter()
            .fold(0_u64, |acc, run| acc.saturating_add(run.1));
        let busiest = busy.into_iter().max().unwrap_or(0);

        Ok(Plan {
            span: (self.total.saturating_sub(inside))
                .saturating_add(busiest)
                .saturating_add(EPOCH),
            order,
            runs: runs.into_iter().map(|run| run.0).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::exec;
    use milp_core::index::Key as _;

    use crate::barrier::coord::{ColIdx, EqIdx};
    use crate::barrier::numeric::plan;
    use crate::barrier::{fixture, graph, symbolic};
    use crate::sparse;

    // Rows joined in a ring of `length` and as many chains hanging from one row as `chains` has,
    // each as long as it says.
    fn pattern(length: u32, chains: &[u32]) -> symbolic::Symbolic {
        let mut pairs: Vec<(u32, u32)> = (0..length).map(|at| (at, (at + 1) % length)).collect();
        let mut rows = length;
        for &chain in chains {
            let mut above = 0;
            for _ in 0..chain {
                pairs.push((above, rows));
                above = rows;
                rows += 1;
            }
        }
        let lines = pairs.into_iter().map(|(a, b)| {
            let mut line = vec![a, b];
            line.sort_unstable();
            line.dedup();
            line.into_iter().map(|row| (EqIdx::from_slot(row), 1.0))
        });
        let by_column: sparse::Lines<EqIdx, f64> = sparse::Lines::from_lines(lines);
        let mut clock = fixture::clock();
        let kept = vec![true; by_column.count() as usize];
        let by_row = by_column.transposed::<ColIdx>(rows);
        let graph = graph::Graph::normal(&by_row, &by_column, &kept, &mut clock)
            .unwrap()
            .unwrap();
        let order = fixture::order(&graph, &mut clock);

        fixture::symbolic(&graph, &order, &mut clock)
    }

    fn workers(count: u16) -> exec::WorkerCount {
        exec::WorkerCount::new(count).unwrap()
    }

    #[test]
    fn branches_are_shared_once_they_outweigh_an_epoch() {
        let forked = pattern(40, &[60_000; 4]);
        let total = plan::Tree::new(&forked).unwrap().total;
        let mut before = total;
        for count in [2, 4, 8, 64] {
            let plan = plan::Plan::new(&forked, workers(count)).unwrap().unwrap();
            let least = total / u64::from(count.min(4)) + plan::EPOCH;
            assert!(plan.span <= before, "more workers, {plan:?}");
            assert!(4 * plan.span < 5 * least, "{plan:?} of {total}");
            before = plan.span;
        }

        for small in [pattern(3, &[]), pattern(40, &[300; 4])] {
            assert_eq!(plan::Plan::new(&small, workers(4)), Ok(None));
        }
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(64))]

        #[test]
        fn runs_are_apart_in_order_and_hold_all_panels_below_their_own(
            length in 1_u32..30,
            chains in prop::collection::vec(0_u32..60, 0..8),
            grain in 0_u64..20_000,
        ) {
            let symbolic = pattern(length, &chains);
            let tree = plan::Tree::new(&symbolic).unwrap();
            let plan = tree.cut(grain, workers(3)).unwrap();
            let panels = symbolic.work().len();

            prop_assert!(plan.runs.iter().all(|run| run.start < run.end && run.end <= panels));
            prop_assert!(plan.runs.is_sorted_by(|a, b| a.end <= b.start));
            prop_assert!(plan.span <= tree.total + plan::EPOCH);
            let mut order = plan.order.clone();
            order.sort_unstable();
            prop_assert_eq!(order, (0..plan.runs.len()).collect::<Vec<_>>());
            let home = |panel: usize| plan.runs.iter().position(|run| run.contains(&panel));
            for panel in 0..panels {
                if let Some(parent) = symbolic.parent(panel).unwrap()
                    && home(parent).is_some()
                {
                    prop_assert_eq!(home(panel), home(parent));
                }
            }
        }
    }
}
