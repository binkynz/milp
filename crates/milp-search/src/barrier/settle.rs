//! Settlement of a parallel tree epoch against the work limit, as if its workers had run one
//! after another.

use milp_core::clock;
use milp_heur::scheduler;
use milp_model::kernel::estimate;

use crate::branch::{eval, worker};
use crate::{epoch, node_tasks};

/// Cuts `results`, sorted by `WorkerId`, at the work `remaining` before the limit.
///
/// The workers of an epoch run side by side, each stopped only by the whole of `remaining`, so
/// together they may spend several times as much. In `WorkerId` order, a worker counts whole if
/// its work fits into what the ones ahead left. The first one that does not fit is charged what
/// was left and keeps the incumbents found within it; its node and those of all later workers go
/// back to the open work. Any larger limit commits the same incumbents first, with the same
/// stamps. A worker with nothing ahead of it was stopped by its exact remainder and always counts
/// whole.
pub(super) fn settle_within_limit(
    results: &mut [node_tasks::WorkerTaskResult],
    plan: &epoch::EpochPlan,
    remaining: Option<u64>,
) {
    let Some(limit) = remaining else {
        return;
    };
    let mut ahead = 0_u64;
    for res in results {
        let spent = res.clock_delta.sub_ticks();
        let left = limit.saturating_sub(ahead);
        if ahead == 0 || spent <= left {
            ahead = ahead.saturating_add(spent);
        } else {
            cut_result(res, plan, left);
            ahead = limit;
        }
    }
}

/// Reduces `res` to the incumbents found within its first `left` sub-ticks and reopens its node.
fn cut_result(res: &mut node_tasks::WorkerTaskResult, plan: &epoch::EpochPlan, left: u64) {
    let worker_id = res.worker_id;
    let node = plan
        .assignments
        .iter()
        .find(|a| a.worker_id == worker_id)
        .and_then(|a| a.node.clone());
    let mut candidates = if left == 0 {
        Vec::new()
    } else {
        std::mem::take(&mut res.primal.candidates)
    };
    candidates.retain(|c| c.found_sub_ticks <= left);

    *res = node_tasks::WorkerTaskResult {
        worker_id,
        epoch_delta: worker::WorkerEpochDelta::default(),
        tree: node_tasks::snapshot::WorkerTreeOutput {
            spawned: node.into_iter().collect(),
            paused_task: None,
            tree_delta: estimate::TreeDelta::default(),
        },
        primal: node_tasks::snapshot::WorkerPrimalOutput {
            candidates,
            heur_delta: scheduler::SchedulerDelta::new(),
            last_primals: None,
            frac_snapshot: None,
        },
        separated_cuts: Vec::new(),
        leaf_closure_proof: eval::LeafClosureProof::Proven,
        clock_delta: clock::ClockDelta::new(worker_id, clock::UnweightedStats::default(), left),
        #[cfg(feature = "vipr")]
        vipr_fragment: None,
    };
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, space::node as space_node};
    use milp_exact::number;
    use milp_heur::{self as heur, scheduler};
    use milp_model::kernel::{estimate, metrics};

    use crate::branch::{eval, store, worker};
    use crate::{self as search, epoch, node_tasks};

    fn incumbent(objective: i64) -> search::IncumbentRecord {
        search::IncumbentRecord::new(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(objective),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            0,
            0,
            Vec::new(),
            milp_core::space::lazy::Source::Heuristic,
            search::Discovery::new(heur::ExecutionStage::Tree, metrics::Phase::NodeLp, 0),
        )
    }

    fn node(sequence: u64) -> store::StoredNode {
        store::StoredNode::root(space_node::NodeId::new(0, sequence), 0)
    }

    /// Worker `w` branched node `w + 1` in 100 units and found an incumbent after 40 and after 90.
    fn epoch_of(workers: u16) -> (epoch::EpochPlan, Vec<node_tasks::WorkerTaskResult>) {
        let ids = (0..workers).map(clock::WorkerId::new);
        let assignments = ids
            .clone()
            .map(|worker_id| epoch::WorkerEpochAssignment {
                worker_id,
                kind: search::EpochTaskKind::NodeBatch,
                node: Some(node(u64::from(worker_id.get()) + 1)),
                tree_heur: None,
                tree_heur_cap_sub_ticks: None,
                heur_mode: epoch::TreeHeurMode::SingleSlot,
                apply_tree_cuts: false,
                work_cap_sub_ticks: 100,
            })
            .collect();
        let results = ids
            .map(|worker_id| node_tasks::WorkerTaskResult {
                worker_id,
                epoch_delta: worker::WorkerEpochDelta::default(),
                tree: node_tasks::snapshot::WorkerTreeOutput {
                    spawned: vec![node(1_000), node(1_001)],
                    paused_task: None,
                    tree_delta: estimate::TreeDelta::default(),
                },
                primal: node_tasks::snapshot::WorkerPrimalOutput {
                    candidates: [40_u64, 90]
                        .into_iter()
                        .map(|found_sub_ticks| node_tasks::snapshot::FoundIncumbent {
                            record: incumbent(-i64::try_from(found_sub_ticks).expect("small")),
                            found_sub_ticks,
                        })
                        .collect(),
                    heur_delta: scheduler::SchedulerDelta::new(),
                    last_primals: None,
                    frac_snapshot: None,
                },
                separated_cuts: Vec::new(),
                leaf_closure_proof: eval::LeafClosureProof::Unproved,
                clock_delta: clock::ClockDelta::new(
                    worker_id,
                    clock::UnweightedStats::default(),
                    100,
                ),
                #[cfg(feature = "vipr")]
                vipr_fragment: None,
            })
            .collect();
        (epoch::EpochPlan { assignments }, results)
    }

    /// Per worker: charged work, incumbents kept, and whether its own node is open again.
    fn settled(remaining: Option<u64>) -> Vec<(u64, usize, bool)> {
        let (plan, mut results) = epoch_of(3);
        super::settle_within_limit(&mut results, &plan, remaining);
        results
            .iter()
            .map(|res| {
                let own = space_node::NodeId::new(0, u64::from(res.worker_id.get()) + 1);
                let reopened = res.tree.spawned.iter().map(|n| n.id).eq([own]);
                assert_eq!(
                    reopened,
                    res.leaf_closure_proof == eval::LeafClosureProof::Proven,
                    "a reopened node closes no leaf"
                );
                (
                    res.clock_delta.sub_ticks(),
                    res.primal.candidates.len(),
                    reopened,
                )
            })
            .collect()
    }

    #[test]
    fn epoch_past_the_limit_is_cut_at_the_first_worker_that_does_not_fit() {
        let whole = (100, 2, false);
        for fits in [None, Some(300), Some(1_000)] {
            assert_eq!(settled(fits), vec![whole; 3], "{fits:?}");
        }
        // The cut worker keeps what it found in time; later workers never started.
        assert_eq!(settled(Some(290)), vec![whole, whole, (90, 2, true)]);
        assert_eq!(settled(Some(289)), vec![whole, whole, (89, 1, true)]);
        assert_eq!(settled(Some(139)), vec![whole, (39, 0, true), (0, 0, true)]);
        assert_eq!(settled(Some(100)), vec![whole, (0, 0, true), (0, 0, true)]);
        // Worker 0 was stopped by its exact remainder: its last operation may run over.
        assert_eq!(settled(Some(98)), vec![whole, (0, 0, true), (0, 0, true)]);
    }
}
