use milp_core::problem::{self, builder, column, constraint, objective};
use milp_core::space::validity;
use milp_core::{clock, domain, row_origin};
use milp_cuts::pool;
use milp_model::kernel::{cut, cut_proof};
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;

use super::super::aging;

fn upper_cut(prob: &problem::Problem, col: column::Id, upper: i64) -> cut::Cut {
    let proof = cut_proof::CutProof::combined(
        validity::ValidityGuard::from_authorized(prob.validity(), false),
        cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
    );
    cut::Cut::new(cut::SeparatorSlot::Mir, vec![(col, 1)], upper, proof).expect("cut")
}

/// Root LP over `n` binaries with one tracked cut `x_i <= 1` per column.
struct Fixture {
    prob: problem::Problem,
    cols: Vec<column::Id>,
    mip: policy::MipPolicy,
    lp: session::LpSession,
    pool: pool::CutPool,
    ledger: super::RootCutLedger,
    clk: clock::DetClock,
}

impl Fixture {
    fn new(n: usize) -> Self {
        let mut b = builder::Builder::new();
        let cols: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        b.add_linear_domain(
            cols.iter().map(|&c| (c, 1)).collect::<Vec<_>>(),
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            objective::Sense::Minimize,
            cols.iter().map(|&c| (c, 1)).collect::<Vec<_>>(),
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let mip = policy::MipPolicy::default();
        let lp = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
        let mut fx = Self {
            prob,
            cols,
            mip,
            lp,
            pool: pool::CutPool::with_capacity(n.max(1)),
            ledger: super::RootCutLedger::default(),
            clk: clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform()),
        };
        for col in fx.cols.clone() {
            let stamped = fx.pool.insert(upper_cut(&fx.prob, col, 1)).expect("insert");
            fx.apply(col, stamped);
        }
        fx
    }

    fn apply(
        &mut self,
        col: column::Id,
        stamped: row_origin::StampedPoolRef,
    ) -> basis::DynamicRowId {
        let row_id = self
            .lp
            .append_integer_row(&[(col, 1)], domain::Range::AtMost(1))
            .expect("append");
        self.lp.set_dynamic_cut_ref(row_id, stamped);
        self.pool.mark_active(stamped.row_ref);
        self.ledger.track(row_id, stamped);
        row_id
    }

    fn age(&mut self) -> super::Deactivation {
        aging::deactivate_stale_cuts_and_age_pool(
            &self.mip,
            &mut self.lp,
            &mut self.pool,
            &mut self.ledger,
            None,
            &mut self.clk,
        )
        .expect("age")
    }

    fn set_streak(&mut self, idx: usize, streak: u32) {
        self.ledger.rows.get_mut(idx).expect("row").slack_streak = streak;
    }

    fn row(&self, idx: usize) -> super::AppliedRow {
        *self.ledger.rows.get(idx).expect("row")
    }

    fn col(&self, idx: usize) -> column::Id {
        *self.cols.get(idx).expect("col")
    }

    fn state(&self, stamped: row_origin::StampedPoolRef) -> Option<pool::PoolEntryState> {
        self.pool.entry(stamped.row_ref).map(pool::PoolEntry::state)
    }

    /// Every tracked row is an active LP row holding exactly its live, active pool cut.
    fn assert_synced(&self) {
        let active = self.lp.active_dynamic_cut_rows();
        for row in &self.ledger.rows {
            let entry = row.entry(&self.pool).expect("live entry");
            assert_eq!(entry.state(), pool::PoolEntryState::ActiveInLp);
            let lp_row = active
                .iter()
                .find(|r| r.row_id == row.row_id)
                .expect("active LP row");
            assert_eq!(lp_row.terms, entry.cut().terms());
            assert_eq!(lp_row.range, domain::Range::AtMost(entry.cut().upper()));
        }
    }
}

#[test]
fn deactivation_drops_row_pool_and_ledger_state_together_across_sizes() {
    for n in [1_usize, 4, 12, 48] {
        let mut fx = Fixture::new(n);
        let before = fx.ledger.rows.clone();
        let noop = fx
            .ledger
            .deactivate_and_sync(&mut fx.lp, &mut fx.pool, |_, _| false)
            .expect("noop");
        assert_eq!(noop, super::Deactivation::default());
        assert_eq!(fx.ledger.rows, before, "n={n}");

        let mut idx = 0_usize;
        let outcome = fx
            .ledger
            .deactivate_and_sync(&mut fx.lp, &mut fx.pool, |_, _| {
                idx += 1;
                idx % 2 == 1
            })
            .expect("drop");
        assert_eq!(outcome.dropped, n.div_ceil(2), "n={n}");
        assert_eq!(outcome.compacted, n == 48, "n={n}");
        if outcome.compacted {
            fx.ledger
                .resync_after_compaction(&fx.lp, &fx.pool, &mut fx.clk);
        }

        assert_eq!(fx.ledger.len(), n / 2, "n={n}");
        assert_eq!(fx.lp.dynamic_cut_count(), n / 2, "n={n}");
        assert_eq!(fx.pool.active_len(), n / 2, "n={n}");
        fx.assert_synced();
        for (i, row) in before.iter().enumerate() {
            let want = if i % 2 == 0 {
                pool::PoolEntryState::Dormant
            } else {
                pool::PoolEntryState::ActiveInLp
            };
            assert_eq!(fx.state(row.stamped), Some(want), "n={n} i={i}");
        }
    }
}

// Eviction frees a slot for an unrelated cut under the same row reference. The row tracked
// before must neither borrow the new cut's data nor change its residency.
#[test]
fn reused_pool_slot_never_aliases_the_evicted_cut() {
    let mut fx = Fixture::new(3);
    let old = fx.row(1);
    let old_col = fx.col(1);
    assert!(fx.pool.remove(old.stamped.row_ref).is_some());
    let reused = fx
        .pool
        .insert(upper_cut(&fx.prob, old_col, 0))
        .expect("reuse");
    assert_eq!(reused.row_ref, old.stamped.row_ref);
    assert_ne!(reused.generation, old.stamped.generation);
    fx.pool.mark_active(reused.row_ref);

    assert!(old.entry(&fx.pool).is_none());
    assert!(old.is_stale(&fx.pool, u32::MAX));
    assert!(!fx.ledger.live_refs(&fx.pool).contains(&reused.row_ref));
    assert_eq!(fx.ledger.live_entries(&fx.pool).len(), 2);

    let activations = |fx: &Fixture| fx.pool.entry(reused.row_ref).map(|e| e.activations());
    let before = activations(&fx);
    fx.ledger.refresh_tight(&mut fx.pool);
    fx.ledger.protect_from_eviction(&mut fx.pool, 0);
    assert_eq!(activations(&fx), before);

    let outcome = fx.age();
    assert_eq!(outcome.dropped, 1);
    assert_eq!(fx.state(reused), Some(pool::PoolEntryState::ActiveInLp));
    assert!(fx.ledger.rows.iter().all(|r| r.row_id != old.row_id));
    fx.assert_synced();
}

#[test]
fn tracking_preserves_original_generation_and_rejects_reused_slot() {
    let mut fx = Fixture::new(1);
    let old = fx.row(0);
    let col = fx.col(0);
    assert!(fx.pool.remove(old.stamped.row_ref).is_some());
    let reused = fx.pool.insert(upper_cut(&fx.prob, col, 0)).expect("reuse");
    assert_eq!(reused.row_ref, old.stamped.row_ref);
    assert_ne!(reused.generation, old.stamped.generation);

    fx.apply(col, old.stamped);
    assert_eq!(fx.row(1).stamped, old.stamped);
    assert!(fx.row(1).entry(&fx.pool).is_none());
    assert!(fx.row(1).is_stale(&fx.pool, u32::MAX));
    assert!(fx.row(0).entry(&fx.pool).is_none());

    // An empty slot also leaves the row stale from the start.
    assert!(fx.pool.remove(reused.row_ref).is_some());
    fx.apply(col, reused);
    assert!(fx.row(2).is_stale(&fx.pool, u32::MAX));
}

#[test]
fn deactivate_keeps_entry_active_when_duplicate_row_survives() {
    let mut fx = Fixture::new(2);
    let shared = fx.row(0).stamped;
    let col = fx.col(0);
    let dup_id = fx.apply(col, shared);
    assert_eq!(fx.state(shared), Some(pool::PoolEntryState::ActiveInLp));

    let outcome = fx
        .ledger
        .deactivate_and_sync(&mut fx.lp, &mut fx.pool, |row, _| row.row_id == dup_id)
        .expect("drop duplicate");
    assert_eq!(outcome.dropped, 1);
    assert_eq!(fx.state(shared), Some(pool::PoolEntryState::ActiveInLp));
    fx.assert_synced();
}

#[test]
fn append_and_bind_skips_reused_pool_slot() {
    let mut fx = Fixture::new(2);
    let old = fx.row(0);
    let col = fx.col(0);
    assert!(fx.pool.remove(old.stamped.row_ref).is_some());
    let reused_cut = upper_cut(&fx.prob, col, 0);
    let reused = fx.pool.insert(reused_cut).expect("reuse");
    assert_eq!(reused.row_ref, old.stamped.row_ref);
    assert_ne!(reused.generation, old.stamped.generation);
    assert_eq!(fx.state(reused), Some(pool::PoolEntryState::Dormant));

    let batch = vec![crate::cut_apply::QueuedCut {
        stamped: Some(old.stamped),
        cut: upper_cut(&fx.prob, col, 1),
        is_new: true,
    }];
    let applied = crate::cut_apply::append_and_bind(&mut fx.lp, &mut fx.pool, batch).expect("bind");
    assert_eq!(applied.len(), 1);
    assert_eq!(fx.state(reused), Some(pool::PoolEntryState::Dormant));
    assert_eq!(
        fx.lp
            .active_dynamic_cut_refs()
            .iter()
            .filter(|r| r.as_ref() == Some(&reused.row_ref))
            .count(),
        1
    );
}

#[test]
fn stale_rows_leave_the_lp_but_applied_pool_entries_are_never_evicted() {
    let mut fx = Fixture::new(2);
    let (r0, r1) = (fx.row(0), fx.row(1));

    // The default LP age is 4: a streak of 3 stays, however often the pool ages.
    fx.set_streak(0, 3);
    for _ in 0..10 {
        assert_eq!(fx.age().dropped, 0);
        fx.assert_synced();
    }
    assert!(fx.clk.spent_sub_ticks() > 0);

    fx.set_streak(1, 4);
    assert_eq!(fx.age().dropped, 1);
    assert_eq!(fx.ledger.rows.len(), 1);
    assert_eq!(fx.state(r1.stamped), Some(pool::PoolEntryState::Dormant));

    // Re-applying the parked cut restarts its streak; an interior stale row then drops alone.
    let col = fx.col(1);
    let reapplied = fx.apply(col, r1.stamped);
    fx.set_streak(0, 10);
    assert_eq!(fx.age().dropped, 1);
    assert_eq!(fx.row(0).row_id, reapplied);
    assert_eq!(fx.row(0).slack_streak, 0);
    assert!(fx.state(r0.stamped).is_some());

    for _ in 0..10 {
        assert_eq!(fx.age().dropped, 0);
        fx.assert_synced();
    }
}

#[test]
fn resync_ignores_untracked_rows_and_keeps_streaks() {
    let mut fx = Fixture::new(2);
    let untracked = upper_cut(&fx.prob, fx.col(0), 2);
    fx.lp
        .append_global_integer_row(untracked.terms(), domain::Range::AtMost(untracked.upper()))
        .expect("global");
    fx.set_streak(1, 2);
    let before = fx.ledger.rows.clone();

    fx.ledger
        .resync_after_compaction(&fx.lp, &fx.pool, &mut fx.clk);
    assert_eq!(fx.ledger.rows, before);
}

#[test]
fn resync_does_not_bind_dropped_cut_to_renumbered_row() {
    let mut fx = Fixture::new(3);
    let (r1, r2) = (fx.row(1), fx.row(2));
    let outcome = fx
        .lp
        .deactivate_dynamic_cuts(&[r1.row_id])
        .expect("deactivate");
    assert_eq!(outcome, session::DeactivateOutcome::InPlace);

    // Simulate stale ids: the dropped cut claims the row now holding the last cut.
    fx.ledger.rows = vec![
        super::AppliedRow {
            row_id: r2.row_id,
            ..r1
        },
        super::AppliedRow {
            row_id: r1.row_id,
            ..r2
        },
    ];
    fx.ledger
        .resync_after_compaction(&fx.lp, &fx.pool, &mut fx.clk);

    assert_eq!(fx.ledger.rows, vec![r2]);
}
