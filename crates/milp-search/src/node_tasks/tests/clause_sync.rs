//! Catch-up of worker clause stores from the shared batch log.

use std::sync::{Arc, Mutex};

use milp_core::space::validity;
use milp_core::{clock, domain, exec, problem, util};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur::scheduler;
use milp_model::kernel::{conflict, metrics, regime, trail};
use milp_model::policy;

use crate::SolveDriver as _;
use crate::branch::{learn, reduced_costs, state, store};
use crate::commit::clause_log;
use crate::node_tasks::{live_dive, snapshot};
use crate::{self as search, barrier, commit, epoch, node_tasks};

/// Two-worker runner over `COLUMNS` free binaries, whose clause store holds `MAX_CLAUSES`.
struct Fixture {
    ctx: Arc<state::LevelContext>,
    mip: policy::MipPolicy,
    runner: barrier::BarrierRunner,
    coord: commit::CoordinatorState,
    columns: Vec<problem::column::Id>,
}

const COLUMNS: usize = 24;
const MAX_CLAUSES: usize = 128;

impl Fixture {
    fn new() -> Self {
        let mut b = problem::builder::Builder::new();
        let columns: Vec<_> = (0..COLUMNS).map(|_| b.add_binary().expect("x")).collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            columns.iter().map(|&x| (x, 1)).collect::<Vec<_>>(),
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .expect("obj");
        let bundle =
            state::ProblemBundle::unreduced(Arc::new(b.build().expect("prob"))).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).expect("ctx"));
        let mut mip = policy::MipPolicy::default();
        mip.kernel.max_clauses =
            policy::PositiveCount::const_new(u32::try_from(MAX_CLAUSES).expect("cap"));
        let lowered = Arc::new(
            milp_model::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model)
                .expect("lp"),
        );
        let runner = barrier::BarrierRunner::new_with_lowered(
            exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("two")),
            exec::SolveId::new(1),
            &ctx,
            lowered,
            None,
            &mip,
            0,
        )
        .expect("runner");
        let coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier: store::FrontierQueue::new(mip.branch.node_selection),
            cut_pool: pool::CutPool::with_capacity(4),
            fixings: reduced_costs::GlobalFixingTable::new(),
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: None,
            held_limits: Vec::new(),
            root_primals: None,
        });

        Self {
            ctx,
            mip,
            runner,
            coord,
            columns,
        }
    }

    /// Batch `step`: `width` distinct ternary clauses, the first repeated from the batch before.
    fn batch(&self, step: usize, width: usize) -> Vec<learn::LearnedClauseRecord> {
        (0..width)
            .map(|k| {
                let n = (step * width + k).saturating_sub(usize::from(k == 0));
                let col = |i: usize| *self.columns.get(i % COLUMNS).expect("col");
                let (i, gap) = (n % COLUMNS, 1 + n / COLUMNS);
                learn::LearnedClauseRecord::new(
                    vec![
                        trail::Literal::lower(col(i), 1),
                        trail::Literal::upper(col(i + gap), 0),
                        trail::Literal::lower(col(i + gap + 7), 1),
                    ],
                    2,
                    validity::ValidityGuard::global(),
                )
            })
            .collect()
    }

    /// Commits `batch` as a barrier does and checks that the shared store was written in place.
    fn commit(&mut self, batch: Vec<learn::LearnedClauseRecord>) {
        assert_eq!(Arc::strong_count(&self.coord.tables.clauses.table), 1);
        let before = Arc::as_ptr(&self.coord.tables.clauses.table);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::MAIN, self.mip.execution.family_weights());
        self.coord
            .tables
            .commit_clauses(batch, self.ctx.objective.active_level, None, &mut clk);
        assert_eq!(Arc::as_ptr(&self.coord.tables.clauses.table), before);
    }

    /// Synchronizes `workers` for one epoch; returns whether the view carried the whole table.
    fn sync(&self, workers: &[u16]) -> bool {
        let plan = epoch::EpochPlan {
            assignments: workers
                .iter()
                .map(|&w| epoch::WorkerEpochAssignment {
                    worker_id: clock::WorkerId::new(w),
                    kind: search::EpochTaskKind::NodeBatch,
                    node: None,
                    work_cap_sub_ticks: 0,
                    heur_mode: epoch::TreeHeurMode::SingleSlot,
                    tree_heur: None,
                    tree_heur_cap_sub_ticks: None,
                    apply_tree_cuts: false,
                })
                .collect(),
        };
        let view = self
            .runner
            .build_epoch_view(barrier::EpochViewInput {
                coord: &self.coord,
                ctx: &self.ctx,
                mip_policy: &self.mip,
                metrics: &metrics::Metrics::new(),
                heur_scheduler: &scheduler::HeurScheduler::default(),
                search_regime: regime::SearchRegime::default(),
                global_clock: &clock::GlobalClock::new(self.mip.execution.family_weights()),
                plan: &plan,
                #[cfg(feature = "vipr")]
                vipr_rec: None,
            })
            .expect("view");
        let pinned = view.tables.clauses.table.is_some();
        assert_eq!(
            Arc::strong_count(&self.coord.tables.clauses.table),
            1 + usize::from(pinned)
        );
        for &w in workers {
            live_dive::sync_worker_epoch_state(&mut util::lock_unpoisoned(self.slot(w)), &view)
                .expect("sync");
        }
        pinned
    }

    fn slot(&self, w: u16) -> &Mutex<node_tasks::WorkerSlot> {
        self.runner.slots.get(usize::from(w)).expect("slot")
    }

    /// Asserts that worker `w` holds the exact state a copy of the shared store would give it.
    fn assert_equals_full_copy(&self, w: u16) {
        let slot = util::lock_unpoisoned(self.slot(w));
        assert_eq!(slot.cursors.clauses_rev, self.coord.tables.clauses.rev);
        assert_eq!(
            slot.cursors.clauses_epoch,
            self.coord.tables.clause_log.store_epoch()
        );
        assert_eq!(
            format!("{:?}", slot.local_clauses),
            format!("{:?}", *self.coord.tables.clauses.table)
        );
    }
}

/// Replaying batches onto an untouched store yields the shared store bit for bit, whether a worker
/// follows every barrier or only every third one, and the shared table is never pinned or copied.
#[test]
fn replayed_batches_equal_a_full_copy_without_pinning_the_table() {
    let mut fx = Fixture::new();
    assert!(fx.sync(&[0, 1]), "a fresh worker starts from a snapshot");

    for step in 0..12 {
        let batch = fx.batch(step, 5);
        fx.commit(batch);
        let workers: &[u16] = if step % 3 == 2 { &[0, 1] } else { &[0] };
        assert!(!fx.sync(workers), "step={step} must not share the table");
        for &w in workers {
            fx.assert_equals_full_copy(w);
        }
    }
    assert_eq!(fx.coord.tables.clause_log.store_epoch(), 0);
    assert!(fx.coord.tables.clauses.table.live_multi_count() > 40);
}

/// A worker that learned clauses of its own keeps them and still gains every shared clause.
#[test]
fn replay_keeps_the_clauses_a_worker_learned_itself() {
    let mut fx = Fixture::new();
    fx.sync(&[0, 1]);
    let own = fx.batch(20, 3);
    let level = fx.ctx.objective.active_level;
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, fx.mip.execution.family_weights());
    learn::ConflictAnalyzer::apply_epoch_clauses(
        &mut util::lock_unpoisoned(fx.slot(1)).local_clauses,
        &own,
        level,
        None,
        &mut clk,
    );
    let batch = fx.batch(0, 5);
    fx.commit(batch.clone());
    assert!(!fx.sync(&[0, 1]));

    let mut slot = util::lock_unpoisoned(fx.slot(1));
    let live = slot.local_clauses.live_multi_count();
    assert_eq!(
        live,
        own.len() + fx.coord.tables.clauses.table.live_multi_count()
    );
    // Offering them all again adds nothing: each one is already stored.
    for known in [&own, &batch] {
        learn::ConflictAnalyzer::apply_epoch_clauses(
            &mut slot.local_clauses,
            known,
            level,
            None,
            &mut clk,
        );
    }
    assert_eq!(slot.local_clauses.live_multi_count(), live);
}

/// A batch that may evict clauses starts a new store incarnation, and so does a replaced store.
/// Workers of the old incarnation then take a snapshot, after which replay resumes.
#[test]
fn eviction_and_replacement_force_one_full_snapshot() {
    let mut fx = Fixture::new();
    fx.sync(&[0, 1]);
    let (mut step, mut peak) = (0, 0);
    while fx.coord.tables.clause_log.store_epoch() == 0 {
        peak = fx.coord.tables.clauses.table.live_multi_count();
        let batch = fx.batch(step, 10);
        fx.commit(batch);
        let evicting = fx.coord.tables.clause_log.store_epoch() != 0;
        assert_eq!(fx.sync(&[0, 1]), evicting, "step={step}");
        fx.assert_equals_full_copy(0);
        step += 1;
        assert!(
            step * 10 <= 2 * MAX_CLAUSES,
            "the store filled up unnoticed"
        );
    }
    assert!(peak + 10 > MAX_CLAUSES);

    let mut replaced = conflict::ConflictStore::from_policy(&fx.mip.kernel);
    let refill = fx.batch(0, 4);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, fx.mip.execution.family_weights());
    learn::ConflictAnalyzer::apply_epoch_clauses(
        &mut replaced,
        &refill,
        fx.ctx.objective.active_level,
        None,
        &mut clk,
    );
    let old_epoch = fx.coord.tables.clause_log.store_epoch();
    fx.coord.tables.replace_clauses(replaced);
    assert_eq!(fx.coord.tables.clause_log.store_epoch(), old_epoch + 1);
    assert!(fx.sync(&[0, 1]));
    fx.assert_equals_full_copy(0);

    let batch = fx.batch(1, 4);
    fx.commit(batch);
    assert!(!fx.sync(&[0, 1]));
    fx.assert_equals_full_copy(1);
}

/// The log covers a gap of exactly `MAX_RETAINED_BATCHES`; one more, or a revision that no batch
/// recorded, falls back to a snapshot for the lagging worker only.
#[test]
fn uncovered_gaps_fall_back_to_a_full_snapshot() {
    for (missed, covered) in [
        (clause_log::MAX_RETAINED_BATCHES, true),
        (clause_log::MAX_RETAINED_BATCHES + 1, false),
    ] {
        let mut fx = Fixture::new();
        fx.sync(&[0, 1]);
        for step in 0..missed {
            let batch = fx.batch(step, 2);
            fx.commit(batch);
            assert!(!fx.sync(&[0]), "an idle worker must not pin the table");
        }
        assert_eq!(fx.sync(&[0, 1]), !covered, "missed={missed}");
        fx.assert_equals_full_copy(0);
        fx.assert_equals_full_copy(1);
    }

    // An insertion outside a barrier commit bumps the revision without logging a batch, whether it
    // is the latest change or a later commit follows it.
    for commit_after in [false, true] {
        let mut fx = Fixture::new();
        fx.sync(&[0, 1]);
        let batch = fx.batch(0, 3);
        fx.commit(batch);
        let unlogged = fx.batch(5, 2);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::MAIN, fx.mip.execution.family_weights());
        learn::ConflictAnalyzer::apply_epoch_clauses(
            Arc::make_mut(&mut fx.coord.tables.clauses.table),
            &unlogged,
            fx.ctx.objective.active_level,
            None,
            &mut clk,
        );
        fx.coord.tables.clauses.rev += 1;
        if commit_after {
            let batch = fx.batch(1, 3);
            fx.commit(batch);
        }
        assert!(fx.sync(&[0, 1]), "commit_after={commit_after}");
        fx.assert_equals_full_copy(0);
        fx.assert_equals_full_copy(1);
    }
}

/// A view that neither covers a worker's gap nor carries the table is reported, not skipped.
#[test]
fn missing_table_is_an_invariant_error() {
    let mut fx = Fixture::new();
    fx.sync(&[0]);
    for step in 0..=clause_log::MAX_RETAINED_BATCHES {
        let batch = fx.batch(step, 1);
        fx.commit(batch);
        fx.sync(&[0]);
    }
    let log = &fx.coord.tables.clause_log;
    let rev = fx.coord.tables.clauses.rev;
    let stale = snapshot::WorkerSyncCursors {
        clauses_rev: 1,
        ..snapshot::WorkerSyncCursors::default()
    };
    assert!(matches!(
        log.catch_up(clock::WorkerId::new(1), &stale, rev, None),
        clause_log::CatchUp::Snapshot
    ));

    let plan_without_worker_1 = epoch::EpochPlan {
        assignments: Vec::new(),
    };
    let view = fx
        .runner
        .build_epoch_view(barrier::EpochViewInput {
            coord: &fx.coord,
            ctx: &fx.ctx,
            mip_policy: &fx.mip,
            metrics: &metrics::Metrics::new(),
            heur_scheduler: &scheduler::HeurScheduler::default(),
            search_regime: regime::SearchRegime::default(),
            global_clock: &clock::GlobalClock::new(fx.mip.execution.family_weights()),
            plan: &plan_without_worker_1,
            #[cfg(feature = "vipr")]
            vipr_rec: None,
        })
        .expect("view");
    let err = live_dive::sync_worker_epoch_state(&mut util::lock_unpoisoned(fx.slot(1)), &view)
        .expect_err("worker 1 is not covered");
    assert!(matches!(
        err,
        search::SearchError::Invariant { detail }
            if detail.at() == "node_tasks::live_dive::missing_clause_table"
    ));
}

/// One and four workers prove the same optimum while learning clauses, and a repeated four-worker
/// solve is identical in every counter.
#[test]
fn clause_sync_is_deterministic_across_worker_counts() {
    let mut b = problem::builder::Builder::new();
    let cols: Vec<_> = (0..22).map(|_| b.add_binary().expect("x")).collect();
    let coef = |i: usize, k: usize| i64::try_from((i * 37 + k * 61 + i * i * 13) % 47 + 5).unwrap();
    for k in 0..3 {
        let terms: Vec<_> = cols
            .iter()
            .enumerate()
            .map(|(i, &x)| (x, coef(i, k)))
            .collect();
        let total: i64 = terms.iter().map(|t| t.1).sum();
        b.add_linear_domain(
            terms,
            domain::Range::AtLeast(total / 2 + 1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
    }
    let costs: Vec<_> = cols
        .iter()
        .enumerate()
        .map(|(i, &x)| (x, coef(i, 5)))
        .collect();
    b.add_level(
        problem::objective::Sense::Minimize,
        costs,
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let mut pol = policy::MipPolicy::default();
    pol.presolve.enabled = policy::Switch::Off;
    pol.cuts.enabled = policy::Switch::Off;
    pol.heur.submip.enabled = policy::Switch::Off;

    let solve = |execution: exec::Execution| {
        let out = search::KernelSearchDriver
            .solve(
                search::SearchRequest::new(&prob, &pol, execution),
                &mut search::NullObserver,
            )
            .expect("solve");
        assert_eq!(out.status, search::SolveStatus::Optimal);
        out
    };
    let four = || {
        solve(exec::Execution::Dedicated(
            exec::WorkerCount::new(4).expect("4"),
        ))
    };
    let (one, first, second) = (solve(exec::Execution::Inline), four(), four());
    let objective = |out: &search::SolveOutcome| -> number::Rational {
        out.incumbent
            .as_ref()
            .expect("optimum")
            .point
            .objective
            .clone()
    };
    assert!(first.metrics.clauses_learned() > 0);
    assert_eq!(objective(&one), objective(&first));
    assert_eq!(objective(&first), objective(&second));
    assert_eq!(
        format!("{:?}", first.metrics),
        format!("{:?}", second.metrics)
    );
}
